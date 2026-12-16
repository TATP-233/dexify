"""Explicit CUDA-graph replay of a toy update (GPU only): a captured update leaves the state the eager
sequence would leave, its capture consumes nothing, and a body that cannot be captured keeps running."""

from __future__ import annotations

import copy
import unittest
import warnings
from contextlib import contextmanager

import torch

from dexify.core.buffer import ReplayBuffer
from dexify.core.cuda_graphs import CapturedUpdate, bind_optimizer, capture, capture_stream, snapshot_tensors
from dexify.core.nn import RunningNorm


def _problem() -> tuple:
    torch.manual_seed(0)
    lin = torch.nn.Linear(32, 32).cuda()
    opt = torch.optim.Adam(lin.parameters(), lr=torch.tensor(1e-2, device="cuda"), fused=True, capturable=True)
    return lin, opt, torch.randn(256, 32, device="cuda"), torch.randn(256, 32, device="cuda"), RunningNorm(32).cuda()


def _body(lin, opt, x, y, norm):
    def body() -> torch.Tensor:
        idx = torch.floor(torch.rand(64, device="cuda") * 256).long()
        norm.update(x[idx])
        opt.zero_grad(set_to_none=False)
        loss = ((lin(norm(x[idx])) - y[idx]) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lin.parameters(), 1.0)
        opt.step()
        return loss.detach()

    return body


def _state(lin, opt, norm) -> list[torch.Tensor]:
    out = [p.detach().clone() for p in lin.parameters()] + [norm.mean.clone(), norm.var.clone(), norm.count.clone()]
    for group in opt.param_groups:
        for p in group["params"]:
            out += [v.clone() for v in opt.state[p].values()]
    return out


@unittest.skipUnless(torch.cuda.is_available(), "CUDA")
class TestCapturedUpdate(unittest.TestCase):
    def test_replayed_updates_match_the_eager_sequence(self) -> None:
        lin, opt, x, y, norm = _problem()
        eager = _body(lin, opt, x, y, norm)
        torch.manual_seed(1234)
        losses = [eager() for _ in range(9)]
        reference = _state(lin, opt, norm)

        lin2, opt2, x2, y2, norm2 = _problem()
        upd = CapturedUpdate(_body(lin2, opt2, x2, y2, norm2), lin2, opt2, norm2)
        torch.manual_seed(1234)
        out = [upd().clone() for _ in range(9)]  # a replay overwrites the outputs of the previous one
        self.assertTrue(upd.replaying)
        for got, want in zip(_state(lin2, opt2, norm2), reference, strict=True):
            self.assertTrue(torch.allclose(got, want, rtol=1e-5, atol=1e-6))
        for got, want in zip(out, losses, strict=True):
            self.assertTrue(torch.allclose(got, want, rtol=1e-4, atol=1e-6))

    def test_capture_leaves_a_total_of_the_body_at_one_step(self) -> None:
        """A running total the body adds to is neither a parameter nor optimizer state: the warm-up runs of
        the capture add to it three times unless it is in ``snapshot`` (the trainer's logged means are)."""
        lin, opt, x, y, norm = _problem()
        total = torch.zeros((), device="cuda")
        inner = _body(lin, opt, x, y, norm)

        def body() -> torch.Tensor:
            total.add_(inner().detach())
            return total

        upd = CapturedUpdate(body, lin, opt, norm, snapshot=lambda: snapshot_tensors([total]))
        torch.manual_seed(1234)
        for _ in range(9):
            upd()
        lin3, opt3, x3, y3, norm3 = _problem()
        eager = _body(lin3, opt3, x3, y3, norm3)
        torch.manual_seed(1234)
        want = torch.zeros((), device="cuda")
        for _ in range(9):
            want.add_(eager())
        self.assertTrue(upd.replaying)
        self.assertTrue(torch.allclose(total, want, rtol=1e-4, atol=1e-6))

    def test_capture_falls_back_to_eager_steps(self) -> None:
        lin, opt, x, y, norm = _problem()

        def body() -> torch.Tensor:
            loss = ((lin(x) - y) ** 2).mean()
            opt.zero_grad(set_to_none=False)
            loss.backward()
            opt.step()
            return loss.detach() + torch.tensor(loss.item())  # a host read: not capturable

        upd = CapturedUpdate(body, lin, opt)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(6):
                upd()
        self.assertTrue(upd.failed)
        # two warm-ups and the call that failed: the failed capture's warm-up runs left nothing behind,
        # so the six calls are exactly six updates
        self.assertEqual(float(next(iter(opt.state.values()))["step"]), 6.0)
        # and the failed capture itself left nothing behind either: the default stream is current again
        # and the generator draws (PyTorch up to 2.13 keeps the generator in its capture state otherwise)
        self.assertEqual(torch.cuda.current_stream(), torch.cuda.default_stream())
        torch.randn(1, device="cuda")
        torch.cuda.synchronize()

    def test_a_capture_that_fails_leaves_nothing_behind(self) -> None:
        """The error of a body that cannot be captured is raised, and the stream, the generator and the
        next capture on that stream all work afterwards."""
        device = torch.device("cuda")
        stream = capture_stream(device)

        def body() -> None:
            torch.zeros(4, device=device)
            torch.cuda.synchronize()  # a host sync: not capturable

        for _ in range(2):
            with self.assertRaises(RuntimeError):
                capture(body, device=device, stream=stream)
            self.assertEqual(torch.cuda.current_stream(), torch.cuda.default_stream())
        torch.randn(1, device="cuda")
        out = torch.zeros(4, device=device)

        def good() -> None:
            out.add_(1.0)

        graph, _ = capture(good, device=device, stream=stream)
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(float(out.sum()), 4.0)

    def test_optimizers_resume_in_the_other_path(self) -> None:
        """A checkpoint of the eager Adam resumes in the graphed path and the other way round: the fused
        capturable Adam reads ``step`` on the device and the eager Adam keeps it on the host, whatever
        the checkpoint's param groups and ``step`` were."""
        torch.manual_seed(0)
        lin = torch.nn.Linear(32, 32).cuda()
        x, y = torch.randn(256, 32, device="cuda"), torch.randn(256, 32, device="cuda")

        def step(opt) -> None:
            opt.zero_grad(set_to_none=False)
            ((lin(x) - y) ** 2).mean().backward()
            opt.step()

        def form(opt) -> tuple[bool, bool, bool, set]:
            """fused, capturable, learning rate on the device, devices of ``step``."""
            return (
                bool(opt.param_groups[0]["fused"]),
                opt.param_groups[0]["capturable"],
                torch.is_tensor(opt.param_groups[0]["lr"]) and opt.param_groups[0]["lr"].is_cuda,
                {opt.state[p]["step"].device.type for p in lin.parameters()},
            )

        eager = torch.optim.Adam(lin.parameters(), lr=1e-3)  # as the eager trainer builds it
        step(eager)
        self.assertEqual(form(eager), (False, False, False, {"cpu"}))
        checkpoint = copy.deepcopy(eager.state_dict())

        graphed = torch.optim.Adam(lin.parameters(), lr=torch.tensor(1e-3, device="cuda"), fused=True, capturable=True)
        graphed.load_state_dict(checkpoint)  # the checkpoint's groups come along
        self.assertEqual(form(graphed), (False, False, False, {"cpu"}))
        bind_optimizer(graphed, torch.tensor(1e-3, device="cuda"), True)
        self.assertEqual(form(graphed), (True, True, True, {"cuda"}))
        step(graphed)
        checkpoint = copy.deepcopy(graphed.state_dict())

        def captured() -> torch.Tensor:  # the form is one an update can be captured in
            step(graphed)
            return lin(x).detach().sum()

        upd = CapturedUpdate(captured, lin, graphed)
        for _ in range(3):
            upd()
        self.assertTrue(upd.replaying)

        resumed = torch.optim.Adam(lin.parameters(), lr=1e-3)
        resumed.load_state_dict(checkpoint)
        self.assertEqual(form(resumed), (True, True, True, {"cuda"}))
        bind_optimizer(resumed, 1e-3, False)
        self.assertEqual(form(resumed), (False, False, False, {"cpu"}))
        step(resumed)

    def test_recording_again_keeps_the_capture_stream(self) -> None:
        """The capture stream belongs to the update: after a reset it records again on the same stream,
        because destroying a CUDA graph releases the cuBLAS workspace of its capture stream, and a
        stream of Torch's pool comes round again for graphs that take a new one per recording."""
        lin, opt, x, y, norm = _problem()
        body = _body(lin, opt, x, y, norm)
        upd = CapturedUpdate(body, lin, opt, norm)
        for _ in range(3):
            upd()
        self.assertTrue(upd.replaying)
        stream = upd.stream
        upd.reset()
        self.assertFalse(upd.replaying)
        for _ in range(3):
            upd()
        self.assertIs(upd.stream, stream)

    def test_buffer_write_records_into_a_graph(self) -> None:
        """``ReplayBuffer.add_at`` is the buffer write of the recorded collect step."""
        buf = ReplayBuffer(capacity=8, num_envs=16, state_dim=3, action_dim=2, xi_dim=1, device="cuda")
        row = torch.full((), 3, dtype=torch.long, device="cuda")
        tr = {k: torch.full(buf.d[k].shape[1:], 7, device="cuda").to(buf.d[k].dtype) for k in buf.fields}

        def body() -> None:
            buf.add_at(tr, row)

        graph, _ = capture(body, device=torch.device("cuda"), stream=capture_stream(torch.device("cuda")))
        graph.replay()
        torch.cuda.synchronize()
        for k in buf.fields:
            self.assertTrue(torch.equal(buf.d[k][3], tr[k]))
            self.assertEqual(float(buf.d[k][4].abs().sum()), 0.0)
        self.assertFalse(bool(buf.trunc[3].any()))

    def test_capture_runs_the_body_only_on_replay(self) -> None:
        calls = []
        buf = torch.zeros(4, device="cuda")

        def body() -> None:
            buf.add_(1.0)
            calls.append(1)

        @contextmanager
        def scope(stream):
            handle = type("Handle", (), {})()
            handle.transitions = []
            yield handle

        graph, handle = capture(body, device=torch.device("cuda"), stream=capture_stream(torch.device("cuda")), scope=scope)
        self.assertEqual(len(calls), 1)  # the record pass
        self.assertEqual(float(buf.sum()), 0.0)
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(float(buf.sum()), 4.0)
        self.assertEqual(len(calls), 1)

    def test_replays_draw_the_random_numbers_eager_draws(self) -> None:
        """A recorded random op consumes the generator like the eager one: the replays continue the
        eager sequence of random numbers, which is what lets a captured update stand in for an eager one."""
        torch.manual_seed(0)
        eager = [torch.rand(4096, device="cuda").clone() for _ in range(5)]
        torch.manual_seed(0)
        slot = [None]

        def body() -> None:
            slot[0] = torch.rand(4096, device="cuda")

        graph, _ = capture(body, device=torch.device("cuda"), stream=capture_stream(torch.device("cuda")))
        drawn = []
        for _ in range(5):
            graph.replay()
            torch.cuda.synchronize()
            drawn.append(slot[0].clone())  # a replay overwrites the output of the previous one
        for got, want in zip(drawn, eager, strict=True):
            self.assertTrue(torch.equal(got, want))


if __name__ == "__main__":
    unittest.main()
