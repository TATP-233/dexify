"""Explicit CUDA-graph replay for fixed-shape training phases.

A body is a Python callable that only launches device work on tensors living at fixed addresses: it must not
synchronize with the host and must not read Python values that change between calls (the graph freezes them).
Random draws go through the default CUDA generator, which PyTorch registers with the graph, so every replay
consumes fresh offsets.
"""

from __future__ import annotations

import gc
import warnings
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any

import torch


@contextmanager
def suspended_gc() -> Iterator[None]:
    """Keep the cyclic collector, and with it every finalizer, out of a capture."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def snapshot_tensors(tensors: list[torch.Tensor]) -> Callable[[], None]:
    """Copy ``tensors`` now; return what writes the copies back in place.

    For a body that mutates state at fixed addresses (parameters, optimizer state, normalizers): call it
    before the capture, so the copies are of the state right before the capture's warm-ups run the body
    for real.
    """
    saved = [t.detach().clone() for t in tensors]

    def restore() -> None:
        with torch.no_grad():
            for tensor, copy in zip(tensors, saved, strict=True):
                tensor.copy_(copy)

    return restore


def state_tensors(*objects: Any) -> list[torch.Tensor]:
    """Every mutable tensor of modules / optimizers: parameters, buffers, gradients and optimizer state."""
    out: list[torch.Tensor] = []

    def add(t: Any) -> None:
        if torch.is_tensor(t) and t.numel() and t.device.type == "cuda":
            out.append(t)

    for obj in objects:
        if isinstance(obj, torch.optim.Optimizer):
            for group in obj.param_groups:
                for p in group["params"]:
                    add(p.grad)
                for k, v in group.items():
                    if k != "params":
                        add(v)
            for state in obj.state.values():
                for v in state.values():
                    add(v)
        else:
            for p in obj.parameters():
                add(p)
                add(p.grad)
            for b in obj.buffers():
                add(b)
    return out


def capture_stream(device: torch.device) -> torch.cuda.Stream:
    """A side stream of ``device`` to capture CUDA graphs into; one per graph, kept with its owner.

    ``torch.cuda.Stream()`` hands out the streams of a pool of 32 in turn, and destroying a CUDA graph
    releases the cuBLAS workspace cached for the stream it was captured on (PyTorch's
    ``CUDAGraph::reset``), an address the graph's cuBLAS kernels keep. A graph recorded on the stream
    of another, still living graph takes that graph's workspace with it when it is dropped, and the
    next replay of the old graph writes into memory that ``torch.cuda.empty_cache()`` has released. So
    graphs that are recorded again, or live next to graphs that are, keep their streams instead of
    taking a new one per capture.
    """
    return torch.cuda.Stream(device=device)


def _end_failed_capture(graph: torch.cuda.CUDAGraph, stream: torch.cuda.Stream, back: torch.cuda.Stream) -> None:
    """Leave as little of a capture that failed as PyTorch allows.

    ``torch.cuda.graph`` ends with ``capture_end``, which throws when the capture was invalidated: before
    it leaves the stream context, so the thread would keep running on the capture stream, and, in PyTorch
    up to 2.13, before it clears the generator's capture state, so the next random draw would fail with
    "Offset increment outside graph capture encountered unexpectedly". Nothing but a capture that ends
    clears that state, hence the small one below. What stays is the memory the failed capture allocated:
    PyTorch before 2.14 never releases the pool of a capture that did not end.
    """
    torch.cuda.set_stream(back)
    with torch.cuda.stream(stream):
        if torch.cuda.is_current_stream_capturing():  # the capture is still open: it would swallow all later work
            try:
                graph.capture_end()
            except Exception:  # noqa: BLE001  ending an invalidated capture throws, after it has ended
                pass
    scratch = torch.empty(1, device=back.device)
    with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=stream, capture_error_mode="thread_local"):
        scratch.zero_()


@contextmanager
def _capturing(
    graph: torch.cuda.CUDAGraph, stream: torch.cuda.Stream, back: torch.cuda.Stream, mode: str
) -> Iterator[None]:
    """``torch.cuda.graph`` on ``stream``, for a capture that may fail: see ``_end_failed_capture``."""
    try:
        with torch.cuda.graph(graph, stream=stream, capture_error_mode=mode):
            yield
    except BaseException:
        try:
            _end_failed_capture(graph, stream, back)
        except Exception:  # noqa: BLE001  the failed capture is the error to report; the cleanup is best effort
            pass
        raise


def capture(
    body: Callable[[], Any],
    *,
    device: torch.device,
    stream: torch.cuda.Stream,
    scope: Callable[[torch.cuda.Stream], AbstractContextManager[Any]] | None = None,
    thread_local: bool = True,
) -> tuple[torch.cuda.CUDAGraph, Any]:
    """Record ``body`` into a CUDA graph without running it, on the side ``stream`` of ``device``.

    Everything ``body`` needs must exist before: lazy allocations, lazy compilation and warm-up runs are
    the caller's job. ``scope``, if given, is entered around ``body`` with the capture stream: a
    simulator bridge that records its own kernels into the Torch graph returns a handle this function
    passes back, whose host-side callbacks the caller replays after every graph replay. Returns the
    graph and that handle (``None`` without ``scope``); the first replay performs the recorded work.
    """
    mode = "thread_local" if thread_local else "global"
    gc.collect()
    with suspended_gc():
        current = torch.cuda.current_stream(device)
        stream.wait_stream(current)
        graph = torch.cuda.CUDAGraph()
        handle = None
        with _capturing(graph, stream, current, mode):
            if scope is None:
                body()
            else:
                with scope(stream) as handle:
                    body()
        current.wait_stream(stream)
    return graph, handle


def bind_optimizer(opt: torch.optim.Optimizer, lr: torch.Tensor | float, graphs: bool) -> None:
    """Put ``opt`` back into the form of its training path, after ``load_state_dict`` restored the
    checkpoint's param groups.

    The graphed path runs fused capturable Adam from a device-resident learning rate and keeps every
    ``step`` on the device, where the captured step reads it; the eager path runs the default Adam from a
    float and keeps ``step`` on the host. A checkpoint of the one resumed in the other would otherwise
    keep the other's form: only the ``map_location`` of the load happened to put ``step`` where the
    graphed path needs it.
    """
    for group in opt.param_groups:
        if graphs:
            group["lr"], group["fused"], group["capturable"] = lr, True, True
        else:
            group["lr"], group["fused"], group["capturable"] = float(lr), None, False
        for p in group["params"]:
            where = p.device if graphs else torch.device("cpu")
            step = opt.state[p].get("step") if p in opt.state else None
            if torch.is_tensor(step) and step.device != where:
                opt.state[p]["step"] = step.to(where)


class CapturedUpdate:
    """Run a fixed-shape update step eagerly during a warm-up, then replay it from a CUDA graph.

    :meth:`__call__` behaves like ``body()``:

    * the first ``warmup`` calls run ``body`` eagerly, so lazy ``torch.compile`` work finishes before
      anything is captured;
    * the next call snapshots the CUDA RNG state and the tensors of ``state``, runs ``body`` three more
      times on a side stream (warms BLAS workspaces and optimizer state), captures it into a CUDA graph,
      restores the snapshot and the RNG state and replays the graph, so this call — like every later one —
      performs exactly one update with the random numbers the eager sequence would have drawn;
    * afterwards every call replays the graph.

    ``state`` holds the modules and optimizers whose tensors ``body`` mutates; everything else it writes
    must be restored by ``snapshot``, which is called before the warm-ups and must return the restore.
    The returned tensors live in the graph's private memory pool and are overwritten by the next replay,
    so they may only be consumed before it.
    """

    def __init__(
        self,
        body: Callable[[], Any],
        *state: Any,
        snapshot: Callable[[], Callable[[], None]] | None = None,
        warmup: int = 2,
        fallback: bool = True,
    ) -> None:
        if warmup < 1:
            raise ValueError(f"CapturedUpdate warmup must be positive, got {warmup}")
        self.body = body
        self.state = state
        self.snapshot = snapshot
        self.warmup = warmup
        self.fallback = fallback
        self.calls = 0
        self.failed = False
        self.graph: torch.cuda.CUDAGraph | None = None
        self.stream: torch.cuda.Stream | None = None
        self.outputs: Any = None

    @property
    def replaying(self) -> bool:
        """Whether the graph exists, so the next call replays."""
        return self.graph is not None

    def reset(self) -> None:
        """Drop the graph; the next call runs ``warmup`` eager steps and captures again."""
        self.calls = 0
        self.failed = False
        self.graph = None
        self.outputs = None

    def __call__(self) -> Any:
        if self.graph is None and not self.failed:
            self.calls += 1
            if self.calls <= self.warmup:
                return self.body()
            try:
                self._capture()
            except Exception as e:  # noqa: BLE001  a capture that cannot succeed leaves the eager step
                if not self.fallback:
                    raise
                self.failed = True
                self.outputs = None
                warnings.warn(f"CUDA graph capture failed ({e!r}); running the update eagerly.", stacklevel=2)
        if self.graph is None:
            return self.body()
        self.graph.replay()
        return self.outputs

    def _capture(self) -> None:
        device = torch.device("cuda", torch.cuda.current_device())
        rng_state = torch.cuda.get_rng_state(device)
        restore = snapshot_tensors(state_tensors(*self.state))
        extra = self.snapshot() if self.snapshot is not None else None
        graph = None
        try:
            # Drop the previous outputs first: their autograd graph keeps the parameters' AccumulateGrad
            # nodes bound to the default stream, which the backward below runs on other streams.
            self.outputs = None
            gc.collect()
            if self.stream is None:
                self.stream = capture_stream(device)
            with suspended_gc():
                current = torch.cuda.current_stream(device)
                side = self.stream
                side.wait_stream(current)
                with torch.cuda.stream(side):
                    for _ in range(3):
                        self.outputs = None
                        self.outputs = self.body()
                    self.outputs = None
                current.wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with _capturing(graph, side, current, "thread_local"):
                    self.outputs = self.body()
        finally:
            # The warm-ups consumed random numbers and moved the state for steps that the replay below
            # redoes: put both back, also when the capture fails.
            restore()
            if extra is not None:
                extra()
            torch.cuda.set_rng_state(rng_state, device)
        self.graph = graph


class _CumprodNoHostSync(torch.autograd.Function):
    """``torch.cumprod(values, 0)`` whose backward never synchronizes with the host.

    ATen's cumprod backward reads the number of zeros in the input on the host to choose between two
    formulas, which CUDA graph capture forbids. Without zeros the VJP is ``reverse_cumsum(grad * result) /
    values``, op for op what ATen computes. With the first zero at ``z``: the same expression for the
    positions before ``z``, ``exclusive_cumprod[z] * reverse_cumsum(grad * tail)[z]`` at ``z`` (``tail`` is
    the cumprod of ``values`` with the positions up to ``z`` replaced by one) and zero after it.
    """

    @staticmethod
    def forward(ctx, values: torch.Tensor, result: torch.Tensor) -> torch.Tensor:
        """Return ``result`` (the caller's ``cumprod``) and save the inputs for the backward."""
        ctx.save_for_backward(values, result)
        return result

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, None]:
        """The cumprod VJP, with the zero cases selected on the device."""
        (grad_output,) = grad_outputs
        values, result = ctx.saved_tensors
        reverse = lambda x: x.flip(0).cumsum(0).flip(0)  # noqa: E731  exclusive-from-the-end cumsum
        out = reverse(grad_output * result) / values
        zero = values == 0
        has_zero = zero.any(0, keepdim=True)
        first = torch.argmax(zero.to(torch.uint8), 0, keepdim=True)
        position = torch.arange(values.shape[0], device=values.device).unsqueeze(1)
        exclusive = torch.cat((torch.ones_like(result[:1]), result[:-1]), 0)
        tail = torch.cumprod(torch.where(position <= first, torch.ones_like(values), values), 0)
        at_zero = (exclusive.gather(0, first) * reverse(grad_output * tail).gather(0, first)).expand_as(out)
        patched = torch.where(position == first, at_zero, torch.where(position < first, out, torch.zeros_like(out)))
        return torch.where(has_zero, patched, out), None


def cumprod_without_host_sync(values: torch.Tensor) -> torch.Tensor:
    """``torch.cumprod(values, 0)`` for a body that is captured in a CUDA graph."""
    return _CumprodNoHostSync.apply(values, torch.cumprod(values, 0))


__all__ = ["CapturedUpdate", "bind_optimizer", "capture", "capture_stream", "cumprod_without_host_sync", "snapshot_tensors", "state_tensors", "suspended_gc"]
