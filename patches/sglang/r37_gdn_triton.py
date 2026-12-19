
import importlib.util as _ilu_gdn
import os as _os_gdn
_GFX928_GDN_CONV = None
try:
    _so = '/work/ext_build_gdn_conv/gfx928_gdn_conv.so'
    if _os_gdn.path.exists(_so):
        _spec = _ilu_gdn.spec_from_file_location('gfx928_gdn_conv', _so)
        _mod = _ilu_gdn.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        _GFX928_GDN_CONV = _mod
        print('[R10] Loaded gfx928_gdn_conv.so in gdn_triton.py', flush=True)
except Exception as _e:
    print(f'[R10] Failed to load gfx928_gdn_conv.so in gdn_triton.py: {_e}', flush=True)


_GFX928_GDN_VERIFY = None
if _os_gdn.environ.get("QWEN4_GFX928_GDN_VERIFY", "0") == "1":
    try:
        _so_v = "/work/ext_build_gdn_verify_r37/gfx928_gdn_verify_r37.so"
        if not _os_gdn.path.exists(_so_v):
            _so_v = "/lab/build_gdn_verify_r37/gfx928_gdn_verify_r37.so"
        if _os_gdn.path.exists(_so_v):
            _spec_v = _ilu_gdn.spec_from_file_location("gfx928_gdn_verify_r37", _so_v)
            _mod_v = _ilu_gdn.module_from_spec(_spec_v)
            _spec_v.loader.exec_module(_mod_v)
            _GFX928_GDN_VERIFY = _mod_v
            print("[R22] Loaded inplace-MTP0 gfx928_gdn_verify_r37.so in gdn_triton.py", flush=True)
    except Exception as _ev:
        print(f"[R16] Failed to load gfx928_gdn_verify.so: {_ev}", flush=True)

import torch

from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)
from sglang.srt.utils import is_cpu, is_npu, is_xpu

if not is_cpu():
    from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
    from sglang.kernels.ops.attention.fla.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )
    from sglang.kernels.ops.attention.fla.fused_recurrent_linear_replayssm import (
        fused_recurrent_gdn_replayssm_decode,
    )
    from sglang.kernels.ops.attention.fla.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )

if is_npu():
    from sgl_kernel_npu.fla.chunk import chunk_gated_delta_rule_npu
    from sgl_kernel_npu.fla.fused_sigmoid_gating_recurrent_decode_optimized import (
        fused_sigmoid_gating_delta_rule_update_decode_npu as fused_sigmoid_gating_delta_rule_update,
    )

    chunk_gated_delta_rule = chunk_gated_delta_rule_npu
elif is_cpu():
    from sgl_kernel.mamba import chunk_gated_delta_rule_cpu

    chunk_gated_delta_rule = chunk_gated_delta_rule_cpu
    fused_sigmoid_gating_delta_rule_update = (
        torch.ops.sgl_kernel.fused_sigmoid_gating_delta_rule_update_cpu
    )
elif is_xpu():
    from sglang.srt.hardware_backend.xpu.kernels.fla.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )


class TritonGDNKernel(LinearAttnKernelBase):
    """Triton-based kernel for GDN (Gated Delta Network) linear attention."""

    supports_packed_decode: bool = not is_cpu() and not is_npu()
    supports_strided_target_verify_qkv: bool = True

    def packed_decode(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        num_v_heads: int,
        head_v_dim: int,
        **kwargs,
    ) -> torch.Tensor:
        """Packed decode fast path: fuse QKV extraction + gating + recurrent
        update into a single Triton kernel, eliminating intermediate tensors
        and extra kernel launches.

        Args:
            mixed_qkv: [B, qkv_dim] packed projection output after conv1d.
            a, b: [B, HV] gating inputs.
            A_log: [HV] log-space decay parameter.
            dt_bias: [HV] time-step bias.
            scale: attention scale factor (typically head_k_dim ** -0.5).
            ssm_states: [num_slots, HV, V, K] full state pool.
            cache_indices: [B] per-request state slot indices.
            num_v_heads: number of value heads (after TP sharding).
            head_v_dim: dimension per value head.

        Returns:
            output tensor of shape [1, B, HV, V] matching the existing
            decode kernel output layout.
        """
        B = mixed_qkv.shape[0]
        # Packed kernel expects output shape [B, 1, HV, V]
        out = mixed_qkv.new_empty(B, 1, num_v_heads, head_v_dim)

        # GDN ReplaySSM buffered decode (slice 1a). Drop-in for the packed
        # decode: same args plus the three per-layer ring caches and the
        # per-row write cursor. When any ring tensor / cursor is None (flag
        # off) we fall through to the byte-identical legacy path below.
        replayssm_d = kwargs.get("replayssm_d")
        replayssm_k = kwargs.get("replayssm_k")
        replayssm_g = kwargs.get("replayssm_g")
        replayssm_write_pos = kwargs.get("replayssm_write_pos")
        # GDN ReplaySSM (slice 2b): optional per-row force-flush (radix track
        # boundary). None when radix tracking is off / flag off; the kernel
        # treats None as "no forced flush" (byte-identical to slice 1a/1b).
        replayssm_force_flush = kwargs.get("replayssm_force_flush")
        if (
            replayssm_d is not None
            and replayssm_k is not None
            and replayssm_g is not None
            and replayssm_write_pos is not None
        ):
            fused_recurrent_gdn_replayssm_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                initial_state=ssm_states,
                d_cache=replayssm_d,
                k_cache=replayssm_k,
                g_cache=replayssm_g,
                out=out,
                ssm_state_indices=cache_indices,
                write_pos=replayssm_write_pos,
                force_flush=replayssm_force_flush,
                use_qk_l2norm_in_kernel=True,
            )
            return out.transpose(0, 1)

        if (
            _GFX928_GDN_CONV is not None
            and B <= 8
            and mixed_qkv.dtype == torch.bfloat16
            and ssm_states.dtype == torch.bfloat16
            and ssm_states.stride(3) == 1 and ssm_states.stride(2) == 128 and ssm_states.stride(1) == 16384
            and ssm_states.size(2) == 128
            and ssm_states.size(3) == 128
            and head_v_dim == 128
        ):
            if not globals().get("_GDN_HIT"): globals()["_GDN_HIT"]=True; print(f"[R10-HIT] gdn_packed_decode B={B} strides={ssm_states.stride()}", flush=True)
            _GFX928_GDN_CONV.gdn_packed_decode(
                mixed_qkv,
                a,
                b,
                A_log,
                dt_bias,
                float(scale),
                ssm_states,
                out,
                cache_indices,
                True,
            )
        else:
            fused_recurrent_gated_delta_rule_packed_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                initial_state=ssm_states,
                out=out,
                ssm_state_indices=cache_indices,
                use_qk_l2norm_in_kernel=True,
            )

        # Convert [B, 1, HV, V] → [1, B, HV, V] to match existing output
        # layout. transpose() returns a view — zero cost.
        return out.transpose(0, 1)

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
        )

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        inplace_update: bool = True,
        **kwargs,
    ) -> tuple:
        recurrent_state = ssm_states
        recurrent_state_indices_args = {"initial_state_indices": cache_indices}
        inplace_update_args = {"inplace_update": inplace_update}
        if is_cpu():
            if not inplace_update:
                raise NotImplementedError(
                    "GDN multi-item scoring is not supported by the CPU chunk kernel"
                )
            inplace_update_args = {}
        elif is_npu():
            if not inplace_update:
                raise NotImplementedError(
                    "GDN multi-item scoring is not supported by the NPU chunk kernel"
                )
            recurrent_state = ssm_states[cache_indices]
            recurrent_state_indices_args = {}
            # The external NPU kernel does not expose the optional write-back
            # control. Its existing behavior is equivalent to True.
            inplace_update_args = {}

        return chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=recurrent_state,
            cu_seqlens=query_start_loc,
            head_first=False,
            use_qk_l2norm_in_kernel=True,
            **recurrent_state_indices_args,
            **inplace_update_args,
        )

    def target_verify(
        self,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        intermediate_states_buffer: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        cache_steps: int,
        retrieve_parent_token: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        B_tv = cache_indices.shape[0]
        if (
            _GFX928_GDN_VERIFY is not None
            and (
                (cache_steps == 1 and 1 <= B_tv <= 64)
                or (cache_steps == 2 and 1 <= B_tv <= 16)
                or (3 <= cache_steps <= 8 and 1 <= B_tv <= 8 and retrieve_parent_token is None)
            )
            and q.dtype == torch.bfloat16
            and ssm_states.dtype == torch.bfloat16
            and intermediate_states_buffer.dtype == torch.bfloat16
            and ssm_states.stride(3) == 1
            and ssm_states.stride(2) == 128
            and ssm_states.stride(1) == 16384
            and intermediate_states_buffer.is_contiguous()
            and q.shape[-1] == 128
            and v.shape[-1] == 128
        ):
            _hits = globals().setdefault("_GDN_TV_HITS", set())
            if (B_tv, cache_steps) not in _hits:
                _hits.add((B_tv, cache_steps))
                print(f"[R17-HIT] gdn_target_verify B={B_tv} cache_steps={cache_steps} q={tuple(q.shape)} parent={retrieve_parent_token is not None}", flush=True)
            return _GFX928_GDN_VERIFY.gdn_target_verify(
                A_log,
                dt_bias,
                q,
                k,
                v,
                a,
                b,
                ssm_states,
                cache_indices,
                query_start_loc,
                intermediate_states_buffer,
                intermediate_state_indices,
                int(cache_steps),
                128.0 ** -0.5,
                True,
            )
        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=False,
            # target_verify specific parameters
            disable_state_update=True,
            intermediate_states_buffer=intermediate_states_buffer,
            intermediate_state_indices=intermediate_state_indices,
            cache_steps=int(intermediate_states_buffer.shape[1]) if intermediate_states_buffer is not None else cache_steps,
            retrieve_parent_token=retrieve_parent_token,
        )
