from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_FAST_TOPK_SUPPORTED_K = (512, 2048)


@cache_once
def _jit_fast_topk_module(topk: int) -> Module:
    """Compile and cache the JIT fast top-k module for a given k."""
    if topk not in _FAST_TOPK_SUPPORTED_K:
        raise RuntimeError(
            f"Unsupported topk {topk}. Supported: {_FAST_TOPK_SUPPORTED_K}"
        )
    args = make_cpp_args(topk, is_arch_support_pdl())
    return load_jit(
        "fast_topk",
        *args,
        cuda_files=["elementwise/fast_topk.cuh"],
        cuda_wrappers=[("fast_topk", f"FastTopKKernel<{args}>::run")],
    )


def _raw_fast_topk(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: torch.Tensor,
) -> torch.Tensor:
    batch = score.shape[0]
    indices = score.new_empty((batch, topk), dtype=torch.int32)
    module = _jit_fast_topk_module(topk)
    module.fast_topk(score, row_starts, indices, lengths)
    return indices


@triton.jit
def _sample_strided_r33_kernel(
    logits_ptr,
    starts_ptr,
    lens_ptr,
    out_ptr,
    stride_m,
    stride_n,
    S: tl.constexpr,
):
    row = tl.program_id(0)
    st = tl.load(starts_ptr + row)
    ln = tl.load(lens_ptr + row)
    offs = tl.arange(0, S)
    step = tl.maximum(ln // S, 1)
    jitter = (row * 131 + 17) % step
    idx = st + offs * step + jitter
    mask = idx < (st + ln)
    vals = tl.load(logits_ptr + row * stride_m + idx * stride_n, mask=mask, other=-1e30)
    tl.store(out_ptr + row * S + offs, vals)


@triton.jit
def _filter_exact_r33_kernel(
    logits_ptr,
    starts_ptr,
    lens_ptr,
    tau_ptr,
    cand_val_ptr,
    cand_idx_ptr,
    cand_cnt_ptr,
    stride_m,
    stride_n,
    MAX_CAND: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    st = tl.load(starts_ptr + row)
    ln = tl.load(lens_ptr + row)
    if ln <= 65536:
        # Mark for fast_topk fallback without scanning short rows
        tl.store(cand_cnt_ptr + row, 0)
        return
    ed = st + ln
    tau = tl.load(tau_ptr + row)

    base_l = logits_ptr + row * stride_m
    base_cv = cand_val_ptr + row * MAX_CAND
    base_ci = cand_idx_ptr + row * MAX_CAND

    write_pos = 0
    offs = tl.arange(0, BLOCK_N)
    pos = st
    while pos < ed:
        col = pos + offs
        in_range = col < ed
        val = tl.load(base_l + col * stride_n, mask=in_range, other=-1e30)
        keep = in_range & (val >= tau)
        cnt = tl.sum(keep.to(tl.int32), axis=0)
        if cnt > 0:
            rel = tl.cumsum(keep.to(tl.int32), axis=0) - 1
            dst = write_pos + rel
            do_store = keep & (dst < MAX_CAND)
            tl.store(base_cv + dst, val, mask=do_store)
            # fast_topk contract: return indices relative to row_starts[row]
            tl.store(base_ci + dst, col - st, mask=do_store)
            write_pos += cnt
        pos += BLOCK_N
    tl.store(cand_cnt_ptr + row, write_pos)


def _sample_guided_exact_topk512_r33(
    score: torch.Tensor,
    lengths: torch.Tensor,
    row_starts: torch.Tensor,
) -> torch.Tensor:
    """100% exact sample-guided Top-512 for long-context Prefill (N > 65536)."""
    M, N = score.shape
    K = 512
    S = 4096
    MAX_CAND = 2560

    sampled = torch.empty((M, S), dtype=torch.float32, device=score.device)
    _sample_strided_r33_kernel[(M,)](
        score,
        row_starts,
        lengths,
        sampled,
        score.stride(0),
        score.stride(1),
        S=S,
        num_warps=4,
    )
    exp_k = float(K) * S / float(N)
    k_s = int(math.ceil(exp_k + 4.5 * math.sqrt(max(exp_k, 1.0))))
    k_s = max(min(k_s, S - 1), 1)
    s_vals, _ = torch.topk(sampled, k_s, dim=1, largest=True, sorted=False)
    tau = s_vals.min(dim=1).values

    cand_val = torch.empty((M, MAX_CAND), dtype=torch.float32, device=score.device)
    cand_idx = torch.empty((M, MAX_CAND), dtype=torch.int32, device=score.device)
    cand_cnt = torch.empty((M,), dtype=torch.int32, device=score.device)

    _filter_exact_r33_kernel[(M,)](
        score,
        row_starts,
        lengths,
        tau,
        cand_val,
        cand_idx,
        cand_cnt,
        score.stride(0),
        score.stride(1),
        MAX_CAND=MAX_CAND,
        BLOCK_N=2048,
        num_warps=8,
        num_stages=1,
    )

    compact_len = cand_cnt.clamp(0, MAX_CAND)
    compact_starts = torch.zeros_like(compact_len)
    top_pos = _raw_fast_topk(cand_val, compact_len, topk=K, row_starts=compact_starts)
    out = torch.gather(cand_idx, 1, top_pos.clamp_min(0).long())

    bad = (lengths <= 65536) | (cand_cnt < K) | (cand_cnt > MAX_CAND)
    n_bad = int(bad.sum().item())
    if n_bad > 0:
        bad_idx = torch.nonzero(bad, as_tuple=False).squeeze(-1)
        out[bad_idx] = _raw_fast_topk(
            score[bad_idx], lengths[bad_idx], topk=K, row_starts=row_starts[bad_idx]
        )
    return out


def fast_topk(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Per-row top-k selection over a fp32 score matrix.

    Row b selects the `topk` largest values in
    ``score[b, row_starts[b] : row_starts[b] + lengths[b]]`` and returns their
    indices relative to ``row_starts[b]``. Slots beyond ``lengths[b]`` are -1.
    Output order within a row is unspecified (atomic collection order).
    """
    batch = score.shape[0]
    if row_starts is None:
        row_starts = torch.zeros(batch, dtype=torch.int32, device=score.device)

    if (
        topk == 512
        and batch >= 128
        and score.shape[1] > 65536
        and score.is_cuda
        and score.dtype == torch.float32
    ):
        return _sample_guided_exact_topk512_r33(score, lengths, row_starts)

    return _raw_fast_topk(score, lengths, topk, row_starts)
