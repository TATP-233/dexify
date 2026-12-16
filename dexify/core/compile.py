"""What the trainer's ``torch.compile`` runs under."""

from __future__ import annotations


def configure_inductor() -> None:
    """The inductor behaviour the compiled trainer relies on (safe to call more than once).

    * ``decompose_mem_bound_mm``: the small matmuls of the state and observation algebra run as fused
      kernels instead of one cuBLAS call each.
    * The generated Triton kernels are compiled without FMA contraction. With it, the LLVM backend of
      Triton 3.8 (torch 2.14) aborts the process on some of the fused pointwise kernels, for the small
      per-thread blocks the pointwise autotune tries ("Cannot BITCAST between types of different
      sizes"); which kernels depends on what inductor fuses, so it cannot be fixed kernel by kernel.
      Without the contraction every operation rounds on its own, as the eager ops do. torch 2.14 ties
      the contraction to ``emulate_precision_casts`` and nothing else, so the one switch is in the
      metadata of every kernel inductor generates.

    Both are private settings of the installed torch; where they have moved, this is a no-op.
    """
    try:
        import torch._inductor.config as ind_cfg

        ind_cfg.decompose_mem_bound_mm = True

        from torch._inductor.codegen import triton as triton_codegen

        kernel = triton_codegen.TritonKernel
        original = kernel.triton_meta_common.__func__
    except Exception:
        return
    if getattr(kernel.triton_meta_common, "_no_fp_fusion", False):
        return

    @classmethod
    def triton_meta_common(cls):
        return {**original(cls), "enable_fp_fusion": False}

    triton_meta_common._no_fp_fusion = True  # type: ignore[attr-defined]
    kernel.triton_meta_common = triton_meta_common


__all__ = ["configure_inductor"]
