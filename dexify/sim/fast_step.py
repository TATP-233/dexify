"""The collect step as two CUDA graphs around the physics step.

``prepare_action`` and ``assess`` (outcome, bookkeeping, masked reset) are fixed-shape passes over all
environments, so they record into CUDA graphs. The physics stays eager: the simulator replays its own
graphs and its transient allocations cannot be captured (UniLab ADR-0231).

    [act graph: features, policy, noise, action filter] -> backend.step_tensor -> [post graph: assess,
    transition, buffer write, world-model normalizers]
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import torch

from ..core.cuda_graphs import capture, capture_stream


class GraphedStepper:
    """Replay a collect step from CUDA graphs; ``step()`` is one collect step.

    ``act()`` returns the control of the step and ``post()`` consumes the transition ``env.assess()``
    returns. Both run eagerly for ``warmup`` steps (lazy compilation, simulator warm-up), then record
    without running: the step in progress replays them. The simulator bridges its reset into the post
    graph through ``torch_graph_capture_scope``; the host callbacks it records there are re-applied
    after every replay. When the environment allocation changes (``reassign_objects``), the sampler
    tables take new shapes and the graphs record again, on the same two side streams. If a capture
    fails, the step keeps running eagerly (still free of host reads) and the failure is reported once.
    """

    def __init__(
        self,
        env,
        act: Callable[[], torch.Tensor],
        post: Callable[[dict[str, torch.Tensor]], Any],
        *,
        warmup: int = 3,
        graphs: bool = True,
    ) -> None:
        self.env = env
        self.act = act
        self.post = post
        self.eager = warmup
        self.enabled = graphs
        env._init_fast_step()
        self.revision = env._fast_revision
        self.act_graph: torch.cuda.CUDAGraph | None = None
        self.post_graph: torch.cuda.CUDAGraph | None = None
        self.act_stream = capture_stream(env.device)
        self.post_stream = capture_stream(env.device)
        self.handle = None
        self._ctrl: torch.Tensor | None = None  # the graphs' outputs (their private memory pool)
        self._out: Any = None
        self.steps = 0

    def _record(self) -> None:
        """Record both graphs without running them."""

        def scope(stream: torch.cuda.Stream):
            return self.env.backend.torch_graph_capture_scope(stream, capture_error_mode="thread_local")

        def act_body() -> None:
            self._ctrl = self.act()

        def post_body() -> None:
            self._out = self.post(self.env.assess())

        device = self.env.device
        self._ctrl = self._out = None
        self.act_graph, _ = capture(act_body, device=device, stream=self.act_stream)
        self.post_graph, self.handle = capture(post_body, device=device, stream=self.post_stream, scope=scope)

    def reset(self) -> None:
        """Drop the graphs: they reference memory that moved (a lazy-SDF resize); the next step is eager
        and the one after it records again."""
        self.act_graph = self.post_graph = None
        self.handle = None
        self.eager = 1

    def step(self) -> Any:
        if self.revision != self.env._fast_revision:
            self.revision = self.env._fast_revision
            self.act_graph = self.post_graph = None
            self.handle = None
            self.eager = 1
        self.steps += 1
        if self.enabled and self.eager == 0:
            if self.act_graph is None:
                try:
                    self._record()
                except Exception as e:  # noqa: BLE001  any capture failure: keep the eager fast step
                    self.act_graph = self.post_graph = None
                    self.handle = None
                    self.enabled = False
                    warnings.warn(f"CUDA graph capture of the collect step failed ({e!r}); running it eagerly.", stacklevel=2)
            if self.enabled:
                self.act_graph.replay()
                self.env.simulate(self._ctrl)
                self.post_graph.replay()
                self.handle.check_replay_guards()
                self.handle.replay_host_transitions()
                return self._out
        ctrl = self.act()
        self.env.simulate(ctrl)
        out = self.post(self.env.assess())
        self.eager = max(0, self.eager - 1)
        return out
