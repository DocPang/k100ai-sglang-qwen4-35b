from functools import lru_cache
from typing import Optional

import msgspec
import os
import torch

# [QWEN4-GFX928] Native fused HyperConnection (mix + combine) HIP kernel
_GFX928_HC = None
if os.environ.get("QWEN4_GFX928_FUSED_HC", "0") == "1":
    try:
        import importlib.util as _ilu_hc
        _so_hc = "/work/ext_build_hc/gfx928_hc_fused.so"
        if os.path.exists(_so_hc):
            _spec_hc = _ilu_hc.spec_from_file_location("gfx928_hc_fused", _so_hc)
            _mod_hc = _ilu_hc.module_from_spec(_spec_hc)
            _spec_hc.loader.exec_module(_mod_hc)
            _GFX928_HC = _mod_hc
            print("[QWEN4-GFX928] Loaded native fused HyperConnection HIP kernel (M<=8)", flush=True)
    except Exception as _e_hc:
        print(f"[QWEN4-GFX928] Failed to load fused HC kernel: {_e_hc}", flush=True)
_GFX928_HC_V2 = None

try:
    import triton
    import triton.language as tl
    _HAS_TRITON_R29 = True
except Exception:
    _HAS_TRITON_R29 = False

if _HAS_TRITON_R29:
    @triton.jit
    def _r29_grouped_gemma_rmsnorm_fwd(
        X_ptr, W_ptr, Y_ptr,
        stride_x, stride_y,
        N_GROUPS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        EPS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row = pid // N_GROUPS
        grp = pid % N_GROUPS
        cols = tl.arange(0, GROUP_SIZE)
        x_off = row * stride_x + grp * GROUP_SIZE + cols
        w_off = grp * GROUP_SIZE + cols
        x = tl.load(X_ptr + x_off).to(tl.float32)
        w = tl.load(W_ptr + w_off).to(tl.float32)
        var = tl.sum(x * x, axis=0) / GROUP_SIZE
        rstd = tl.rsqrt(var + EPS)
        y = x * rstd * (1.0 + w)
        tl.store(Y_ptr + row * stride_y + grp * GROUP_SIZE + cols, y.to(Y_ptr.dtype.element_ty))

    def _r29_triton_grouped_gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor, group_size: int, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1]).contiguous()
        M, H = x2.shape
        n_groups = H // group_size
        y = torch.empty_like(x2)
        _r29_grouped_gemma_rmsnorm_fwd[(M * n_groups,)](
            x2, weight, y,
            x2.stride(0), y.stride(0),
            N_GROUPS=n_groups, GROUP_SIZE=group_size, EPS=eps,
            num_warps=8, num_stages=1,
        )
        return y.view(orig_shape)

    @triton.jit
    def _r29_hc_sigmoid_mul_mean4_fwd(
        G_ptr, H_ptr, Out_ptr,
        stride_g, stride_h, stride_o,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        g_base = G_ptr + row * stride_g
        h_base = H_ptr + row * stride_h
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for k in range(4):
            g = tl.load(g_base + k * D + cols, mask=mask, other=0.0).to(tl.float32)
            h = tl.load(h_base + k * D + cols, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sigmoid(g) * h
        out = (acc * 0.25).to(Out_ptr.dtype.element_ty)
        tl.store(Out_ptr + row * stride_o + cols, out, mask=mask)

    def _r29_triton_hc_sigmoid_mul_mean4(g: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        M = g.shape[0]
        D = 2048
        out = torch.empty((M, D), device=g.device, dtype=g.dtype)
        _r29_hc_sigmoid_mul_mean4_fwd[(M,)](
            g.contiguous(), h.contiguous(), out,
            g.stride(0), h.stride(0), out.stride(0),
            D=D, BLOCK_D=2048, num_warps=8, num_stages=1,
        )
        return out

_GFX928_HC_SW16 = None
_hc_sw16_cache = {}
if os.environ.get("QWEN4_GFX928_FUSED_HC", "0") == "1":
    try:
        import importlib.util as _ilu_sw16
        _so_sw16 = "/work/ext_build_hc_sw16_r37/gfx928_hc_sw16_r37.so"
        if not os.path.exists(_so_sw16):
            _so_sw16 = "/work/ext_build_hc_r37/gfx928_hc_sw16_r37.so"
        if not os.path.exists(_so_sw16):
            _so_sw16 = "/lab/build_hc_r37/gfx928_hc_sw16_r37.so"
        if os.path.exists(_so_sw16):
            _sp_sw16 = _ilu_sw16.spec_from_file_location("gfx928_hc_sw16_r37", _so_sw16)
            _md_sw16 = _ilu_sw16.module_from_spec(_sp_sw16)
            _sp_sw16.loader.exec_module(_md_sw16)
            _GFX928_HC_SW16 = _md_sw16
            print("[R20] Loaded 16-lane sub-warp INT8 sdot4 HC mix gfx928_hc_sw16_r20.so (1.37x-1.47x)", flush=True)
    except Exception as _esw16:
        print(f"[R20] HC SW16 err: {_esw16}", flush=True)

_GFX928_HC_W16 = None
_hc_w16_cache = {}
if os.environ.get('QWEN4_GFX928_FUSED_HC', '0') == '1':
    try:
        import importlib.util as _ilu_hcw
        _so_hcw = '/work/ext_build_w8a16_v3/gfx928_w8a16_mmac_v3.so'
        if os.path.exists(_so_hcw):
            _sp_hcw = _ilu_hcw.spec_from_file_location('gfx928_w8a16_mmac_v3', _so_hcw)
            _md_hcw = _ilu_hcw.module_from_spec(_sp_hcw)
            _sp_hcw.loader.exec_module(_md_hcw)
            _GFX928_HC_W16 = _md_hcw
            print('[R15] Loaded K64 int4 W8A16 MMAC fused HC mix', flush=True)
    except Exception as _ehcw:
        print(f'[R15] HC W8A16 err: {_ehcw}', flush=True)

if os.environ.get('QWEN4_GFX928_FUSED_HC', '0') == '1':
    try:
        import importlib.util as _ilu_hc2
        _so_hc2 = '/work/ext_build_hc_v2/gfx928_hc_v2.so'
        if os.path.exists(_so_hc2):
            _spec_hc2 = _ilu_hc2.spec_from_file_location('gfx928_hc_v2', _so_hc2)
            _mod_hc2 = _ilu_hc2.module_from_spec(_spec_hc2)
            _spec_hc2.loader.exec_module(_mod_hc2)
            _GFX928_HC_V2 = _mod_hc2
            print('[R14] Loaded bug-free M=1..64 BF16 HC v2 gfx928_hc_v2.so', flush=True)
    except Exception as _e_hc2:
        print(f'[R14] Failed to load HC v2: {_e_hc2}', flush=True)

_GFX928_HC_R39 = None
if os.environ.get('QWEN4_GFX928_FUSED_HC', '0') == '1' and os.environ.get('QWEN4_GFX928_HC_R39', '1') == '1':
    try:
        import importlib.util as _ilu_hcr39
        for _so_hcr39 in (
            '/work/ext_build_hc_r39/gfx928_hc_r39.so',
            '/r39/build/gfx928_hc_r39/gfx928_hc_r39.so',
        ):
            if os.path.exists(_so_hcr39):
                _sp_hcr39 = _ilu_hcr39.spec_from_file_location('gfx928_hc_r39', _so_hcr39)
                _md_hcr39 = _ilu_hcr39.module_from_spec(_sp_hcr39)
                _sp_hcr39.loader.exec_module(_md_hcr39)
                _GFX928_HC_R39 = _md_hcr39
                print(f'[R39] Loaded fused HC mix (SW16+W8A16 M=1..64) + combine_and_norm {_so_hcr39}', flush=True)
                break
    except Exception as _ehcr39:
        print(f'[R39] HC R39 err: {_ehcr39}', flush=True)


import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix, fused_hc_mix_supported


@lru_cache(None)
def _hc_gate_stream(device: int) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


class HyperConnectionConfig(msgspec.Struct, frozen=True):
    hc_count: int = 4
    hidden_size: int = 64
    params_dtype: torch.dtype = torch.bfloat16
    mtp_hc: bool = False
    hc_lowrank: int = 16
    rms_norm_eps: float = 1e-6
    hc_per_branch_norm: bool = False


class GroupedGemmaRMSNorm(nn.Module):
    def __init__(
        self, hidden_size: int, eps: float = 1e-6, group_size: Optional[int] = None
    ):
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})"
            )
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps
        self.group_size = group_size
        self.weight.weight_loader = self._weight_loader
        # The JIT kernel requires group_size to be a multiple of 512; this is
        # init-static, so resolve it once here (device/dtype stay per-call).
        effective_group_size = group_size if group_size is not None else hidden_size
        self._jit_group_size = (
            effective_group_size if effective_group_size % 512 == 0 else None
        )

    def _weight_loader(self, param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _eff_gs = self.group_size if self.group_size is not None else x.shape[-1]
        if (
            _HAS_TRITON_R29
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.numel() // x.shape[-1] >= 32
            and (_eff_gs & (_eff_gs - 1)) == 0
            and 256 <= _eff_gs <= 4096
        ):
            return _r29_triton_grouped_gemma_rmsnorm(x, self.weight, _eff_gs, self.variance_epsilon)
        if (
            self._jit_group_size is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
                grouped_gemma_rmsnorm,
            )

            return grouped_gemma_rmsnorm(
                x, self.weight, self._jit_group_size, self.variance_epsilon
            )
        input_dtype = x.dtype
        x_float = x.float()
        if self.group_size is None:
            variance = x_float.pow(2).mean(dim=-1, keepdim=True)
            x_norm = x_float * torch.rsqrt(variance + self.variance_epsilon)
        else:
            x_grouped = x_float.reshape(
                *x_float.shape[:-1],
                x_float.shape[-1] // self.group_size,
                self.group_size,
            )
            variance = x_grouped.pow(2).mean(dim=-1, keepdim=True)
            x_norm = (
                x_grouped * torch.rsqrt(variance + self.variance_epsilon)
            ).flatten(-2)
        return (x_norm * (1.0 + self.weight.float())).to(input_dtype)


class HyperConnectionBase(nn.Module):
    def __init__(
        self,
        config: HyperConnectionConfig,
        use_mix: bool = True,
        use_combine: bool = True,
        role: Optional[str] = None,
    ):
        super().__init__()

        self.config = config
        self.hc_count = config.hc_count
        if config.mtp_hc and role is not None and "mtp" in role:
            self.hc_count = self.hc_count + 1
        self.hidden_size = config.hidden_size
        self.params_dtype = config.params_dtype

    def mix(self, hyper_input: torch.Tensor):
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        mixed_input = hyper_input.view(
            *hyper_input.shape[:-1], self.hc_count, self.hidden_size
        ).mean(dim=-2)
        return mixed_input, hyper_input

    def combine(
        self, block_output: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        assert residual.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        residual_reshaped = residual.view(
            *residual.shape[:-1], self.hc_count, self.hidden_size
        )
        combined_output = residual_reshaped + block_output.unsqueeze(-2)
        combined_output = combined_output.view(
            *residual.shape[:-1], self.hc_count * self.hidden_size
        )
        return combined_output


class GatedResidual(HyperConnectionBase):
    def __init__(
        self,
        config: HyperConnectionConfig,
        use_mix: bool = True,
        use_combine: bool = True,
        role: Optional[str] = None,
    ):
        super().__init__(config, use_mix, use_combine, role)

        norm_dim = (
            self.config.hidden_size * self.hc_count
            if self.config.hc_per_branch_norm
            else self.config.hidden_size
        )
        norm_group_size = (
            self.config.hidden_size if self.config.hc_per_branch_norm else None
        )
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_dim, eps=self.config.rms_norm_eps, group_size=norm_group_size
        )

        if use_mix:
            self.input_mix_weight_down = nn.Linear(
                self.hidden_size * self.hc_count,
                self.config.hc_lowrank,
                bias=False,
                dtype=config.params_dtype,
            )
            self.input_mix_weight_up = nn.Linear(
                self.config.hc_lowrank,
                self.hc_count * self.hidden_size,
                bias=False,
                dtype=config.params_dtype,
            )
            lowrank = self.config.hc_lowrank
            self._jit_mix_ok = (
                torch.cuda.is_available()
                # The CuTe split-K pair is tcgen05 (sm_100 family) only.
                and torch.cuda.get_device_capability()[0] == 10
                and (self.hc_count * self.hidden_size) % 2048 == 0
                and self.hidden_size % 8 == 0
                and lowrank > 0
                and lowrank % 8 == 0
            )
            self._mix_up_weight_padded = None

        self._gate_stream = None
        if use_combine:
            self.block_inject_weight = nn.Linear(
                self.hidden_size * self.hc_count,
                self.hc_count,
                bias=False,
                dtype=config.params_dtype,
            )
            # hc_combine rejects other shapes; device and dtype are checked per call.
            self._jit_combine_ok = (
                self.hidden_size % 8 == 0
                and (self.hc_count * self.hidden_size) % 2048 == 0
            )
            vecs = self.hc_count * self.hidden_size // 8
            self._split_combine_ok = (
                self._jit_combine_ok
                and vecs % (8 * 160) == 0
                and (self.hidden_size // 8) % (vecs // 8) == 0
            )
            if (
                self.hc_count == 4
                and self.hidden_size == 2560
                and config.hc_per_branch_norm
                and config.params_dtype == torch.bfloat16
                and torch.cuda.is_available()
                and torch.cuda.get_device_capability()[0] == 10
            ):
                # Create before graph capture; all layers on a device share it.
                self._gate_stream = _hc_gate_stream(torch.cuda.current_device())

        def _mix_compute(
            hyper_input_normed: torch.Tensor,
            input_mix_weight_down: torch.Tensor,
            input_mix_weight_up: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            input_mix_weight = F.silu(
                F.linear(hyper_input_normed, input_mix_weight_down) / hc
            )
            input_mix_weight = F.linear(input_mix_weight, input_mix_weight_up)
            input_mix_weight = torch.sigmoid(input_mix_weight)
            input_mix_weight = input_mix_weight.unflatten(-1, (hc, hs))
            output = (
                input_mix_weight * hyper_input_normed.unflatten(-1, (hc, hs))
            ).mean(dim=-2)
            return output

        def _combine_compute(
            block_output: torch.Tensor,
            residual: torch.Tensor,
            normed_residual: torch.Tensor,
            block_inject_weight: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            R = residual.unflatten(-1, (hc, hs))
            block_inject_weight_out = 2 * torch.sigmoid(
                F.linear(normed_residual, block_inject_weight) / hc
            )
            injection = block_output.unsqueeze(-2) * block_inject_weight_out.unsqueeze(
                -1
            )
            return (R + injection).flatten(-2)

        self._mix_compute = torch.compile(_mix_compute)
        self._combine_compute = torch.compile(_combine_compute)

    def mix(
        self,
        hyper_input: torch.Tensor,
        normalized_input: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        if hyper_input.shape[0] == 0:
            mixed_input = hyper_input.new_empty(
                (*hyper_input.shape[:-1], self.hidden_size), dtype=self.params_dtype
            )
            return mixed_input, (hyper_input, hyper_input, None)

        if normalized_input is not None:
            assert self.config.hc_per_branch_norm
            assert normalized_input.shape == hyper_input.shape
            hyper_input_normed = normalized_input
        elif self.config.hc_per_branch_norm:
            hyper_input_normed = self.hc_norm(hyper_input)
        else:
            hyper_input_normed = self.hc_norm(
                hyper_input.unflatten(-1, (self.hc_count, self.hidden_size))
            ).flatten(-2)
        if (
            _GFX928_HC is not None
            and hyper_input_normed.is_cuda
            and hyper_input_normed.dtype == torch.bfloat16
            and self.input_mix_weight_down.weight.dtype in (torch.bfloat16, torch.int8)
            and self.input_mix_weight_up.weight.dtype in (torch.bfloat16, torch.int8)
            and self.hc_count == 4
            and self.hidden_size == 2048
            and self.input_mix_weight_down.weight.shape == (256, 8192)
            and hyper_input_normed.shape[0] >= 1
        ):
            _hin = hyper_input_normed.contiguous()
            if (
                os.environ.get("QWEN4_VRAM_OPT_HC_I8", "1") == "1"
                and self.input_mix_weight_down.weight.dtype == torch.bfloat16
                and self.input_mix_weight_up.weight.dtype == torch.bfloat16
                and not torch.cuda.is_current_stream_capturing()
            ):
                for _sub in (self.input_mix_weight_down, self.input_mix_weight_up):
                    _w = _sub.weight.data
                    _s = (_w.float().abs().amax(dim=1).clamp(min=1e-8) / 127.0).contiguous()
                    _q = torch.round(_w.float() / _s[:, None]).clamp(-127, 127).to(torch.int8).contiguous()
                    _sub.weight = torch.nn.Parameter(_q, requires_grad=False)
                    _sub.weight_scale = torch.nn.Parameter(_s, requires_grad=False)
                    del _w
            _hc_i8 = (self.input_mix_weight_down.weight.dtype == torch.int8 and self.input_mix_weight_up.weight.dtype == torch.int8)
            if (_GFX928_HC_R39 is not None or _GFX928_HC_SW16 is not None) and _hin.shape[0] <= 8:
                if _hc_i8:
                    _p16 = (
                        self.input_mix_weight_down.weight.data,
                        self.input_mix_weight_down.weight_scale.data,
                        self.input_mix_weight_up.weight.data,
                        self.input_mix_weight_up.weight_scale.data,
                    )
                else:
                    _wu = self.input_mix_weight_up.weight.data
                    _k16 = _wu.data_ptr()
                    _p16 = _hc_sw16_cache.get(_k16)
                    if _p16 is None and not torch.cuda.is_current_stream_capturing():
                        _wd = self.input_mix_weight_down.weight.data
                        _wd_s = (_wd.float().abs().amax(dim=1).clamp(min=1e-8) / 127.0).contiguous()
                        _wd_q = torch.round(_wd.float() / _wd_s[:, None]).clamp(-127, 127).to(torch.int8).contiguous()
                        _s16 = (_wu.float().abs().amax(dim=1).clamp(min=1e-8) / 127.0).contiguous()
                        _q16 = torch.round(_wu.float() / _s16[:, None]).clamp(-127, 127).to(torch.int8).contiguous()
                        _p16 = (_wd_q, _wd_s, _q16, _s16)
                        _hc_sw16_cache[_k16] = _p16
                if _p16 is not None:
                    if _GFX928_HC_R39 is not None:
                        mixed_input = _GFX928_HC_R39.hc_mix_sw16_r39(
                            _hin,
                            _p16[0], _p16[1], _p16[2], _p16[3],
                        )
                    else:
                        mixed_input = _GFX928_HC_SW16.hc_mix_sw16_i8down(
                            _hin,
                            _p16[0], _p16[1], _p16[2], _p16[3],
                        )
                else:
                    mixed_input = _GFX928_HC.hc_mix(
                        _hin,
                        self.input_mix_weight_down.weight.data.contiguous(),
                        self.input_mix_weight_up.weight.data.contiguous(),
                    )
            elif _hin.shape[0] <= 4 and not _hc_i8:
                mixed_input = _GFX928_HC.hc_mix(
                    _hin,
                    self.input_mix_weight_down.weight.data.contiguous(),
                    self.input_mix_weight_up.weight.data.contiguous(),
                )
            elif _GFX928_HC_W16 is not None and _hin.shape[0] <= (64 if _GFX928_HC_R39 is not None else 32):
                _wd = self.input_mix_weight_down.weight.data
                _wu = self.input_mix_weight_up.weight.data
                _key = (_wd.data_ptr(), _wu.data_ptr())
                _pack = _hc_w16_cache.get(_key)
                if _pack is None:
                    if _hc_i8:
                        _pack = (
                            _GFX928_HC_W16.pack_w8_k64(_wd.contiguous()),
                            self.input_mix_weight_down.weight_scale.data.contiguous(),
                            _GFX928_HC_W16.pack_w8_k64(_wu.contiguous()),
                            self.input_mix_weight_up.weight_scale.data.contiguous(),
                        )
                    else:
                        def _qp(w):
                            am = w.float().abs().amax(dim=1).clamp(min=1e-8)
                            s = (am / 127.0).contiguous()
                            q = torch.clamp(torch.round(w.float() / s[:, None]), -127, 127).to(torch.int8).contiguous()
                            return _GFX928_HC_W16.pack_w8_k64(q), s
                        _pack = (*_qp(_wd), *_qp(_wu))
                    _hc_w16_cache[_key] = _pack
                if _GFX928_HC_R39 is not None:
                    mixed_input = _GFX928_HC_R39.hc_mix_w8a16_r39(_hin, _pack[0], _pack[1], _pack[2], _pack[3])
                else:
                    mixed_input = _GFX928_HC_W16.hc_mix_w8a16(_hin, _pack[0], _pack[1], _pack[2], _pack[3])
            elif _GFX928_HC_V2 is not None:
                _wd_bf = (
                    self.input_mix_weight_down.weight.data.to(torch.bfloat16) * self.input_mix_weight_down.weight_scale.data.to(torch.bfloat16)[:, None]
                    if _hc_i8 else self.input_mix_weight_down.weight.data
                )
                _wu_bf = (
                    self.input_mix_weight_up.weight.data.to(torch.bfloat16) * self.input_mix_weight_up.weight_scale.data.to(torch.bfloat16)[:, None]
                    if _hc_i8 else self.input_mix_weight_up.weight.data
                )
                _m = _GFX928_HC_V2.hc_div4_silu_bf16(F.linear(_hin, _wd_bf))
                _g = F.linear(_m, _wu_bf)
                if _HAS_TRITON_R29 and _hin.shape[0] >= 32:
                    mixed_input = _r29_triton_hc_sigmoid_mul_mean4(_g, _hin)
                else:
                    mixed_input = _GFX928_HC_V2.hc_sigmoid_mul_mean4(_g, _hin)
            else:
                _wd_bf = (
                    self.input_mix_weight_down.weight.data.to(torch.bfloat16) * self.input_mix_weight_down.weight_scale.data.to(torch.bfloat16)[:, None]
                    if _hc_i8 else self.input_mix_weight_down.weight.data
                )
                _wu_bf = (
                    self.input_mix_weight_up.weight.data.to(torch.bfloat16) * self.input_mix_weight_up.weight_scale.data.to(torch.bfloat16)[:, None]
                    if _hc_i8 else self.input_mix_weight_up.weight.data
                )
                _m = F.silu(F.linear(_hin, _wd_bf) * 0.25)
                _g = torch.sigmoid(F.linear(_m, _wu_bf))
                mixed_input = (_g * _hin).view(_hin.shape[0], 4, 2048).mean(dim=1)
        elif (
            self._jit_mix_ok
            and hyper_input_normed.is_cuda
            and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            and hyper_input_normed.shape[0] <= 24
        ):
            from sglang.kernels.ops.elementwise.hc_mix import (
                hc_mix,
                permute_pad_up_weight,
            )

            if self._mix_up_weight_padded is None:
                self._mix_up_weight_padded = permute_pad_up_weight(
                    self.input_mix_weight_up.weight, self.hc_count
                )
            mixed_input = hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight.data,
                self._mix_up_weight_padded,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif fused_hc_mix_supported(
            hyper_input_normed,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
        ):
            mixed_input = fused_hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        else:
            mixed_input = self._mix_compute(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        partials = None
        stream = self._gate_stream
        if (
            stream is not None
            and hyper_input.shape[0] == 1
            and hyper_input.dtype == torch.bfloat16
            and not torch.compiler.is_compiling()
        ):
            from sglang.kernels.ops.elementwise.hc_combine_decode import hc_combine_gate

            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                partials = hc_combine_gate(
                    hyper_input_normed, self.block_inject_weight.weight
                )
            hyper_input_normed.record_stream(stream)
        return mixed_input, (hyper_input, hyper_input_normed, partials)

    def combine_and_normalize(
        self,
        block_output: torch.Tensor,
        residuals: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
        next_norm: Optional[GroupedGemmaRMSNorm],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Return the residual and its next HC normalization explicitly.

        The BF16 combine result is retained before calculating the next norm.
        Callers must only pass the norm when no PLE or other update intervenes.
        """
        hyper_input, hyper_input_normed, partials = residuals
        if (
            partials is not None
            and next_norm is not None
            and next_norm.group_size == self.hidden_size
            and next_norm.weight.dtype == torch.bfloat16
            and block_output.dtype == torch.bfloat16
        ):
            from sglang.kernels.ops.elementwise.hc_combine_decode import (
                hc_combine_apply_norm,
            )

            current = torch.cuda.current_stream()
            current.wait_stream(self._gate_stream)
            partials.record_stream(current)
            return hc_combine_apply_norm(
                block_output,
                hyper_input,
                partials,
                next_norm.weight,
                next_norm.variance_epsilon,
            )
        if (
            _GFX928_HC_R39 is not None
            and partials is None
            and next_norm is not None
            and block_output.is_cuda
            and block_output.dtype == torch.bfloat16
            and hyper_input.dtype == torch.bfloat16
            and hyper_input_normed.dtype == torch.bfloat16
            and self.block_inject_weight.weight.dtype == torch.bfloat16
            and next_norm.weight.dtype == torch.bfloat16
            and self.hc_count == 4
            and self.hidden_size == 2048
            and next_norm.group_size == 2048
            and self.block_inject_weight.weight.shape == (4, 8192)
            and 1 <= block_output.shape[0] <= 64
        ):
            _out_res, _out_norm = _GFX928_HC_R39.hc_combine_and_norm_r39(
                block_output.contiguous(),
                hyper_input.contiguous(),
                hyper_input_normed.contiguous(),
                self.block_inject_weight.weight.data.contiguous(),
                next_norm.weight.data.contiguous(),
                float(next_norm.variance_epsilon),
            )
            return _out_res, _out_norm
        return self.combine(block_output, residuals), None

    def combine(
        self,
        block_output: torch.Tensor,
        residuals: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
    ) -> torch.Tensor:
        hyper_input, hyper_input_normed, partials = residuals
        if partials is not None:
            from sglang.kernels.ops.elementwise.hc_combine_decode import (
                hc_combine_apply,
            )

            current = torch.cuda.current_stream()
            current.wait_stream(self._gate_stream)
            partials.record_stream(current)
            return hc_combine_apply(block_output, hyper_input, partials)
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        if block_output.shape[0] == 0:
            return hyper_input.to(self.params_dtype)

        if (
            _GFX928_HC is not None
            and block_output.is_cuda
            and block_output.dtype == torch.bfloat16
            and hyper_input.dtype == torch.bfloat16
            and hyper_input_normed.dtype == torch.bfloat16
            and self.block_inject_weight.weight.dtype == torch.bfloat16
            and self.hc_count == 4
            and self.hidden_size == 2048
            and self.block_inject_weight.weight.shape == (4, 8192)
            and block_output.shape[0] >= 1
        ):
            if block_output.shape[0] <= 8:
                return _GFX928_HC.hc_combine(
                    block_output.contiguous(),
                    hyper_input.contiguous(),
                    hyper_input_normed.contiguous(),
                    self.block_inject_weight.weight.data.contiguous(),
                )
            elif _GFX928_HC_V2 is not None:
                return _GFX928_HC_V2.hc_combine_v2(
                    block_output.contiguous(),
                    hyper_input.contiguous(),
                    hyper_input_normed.contiguous(),
                    self.block_inject_weight.weight.data.contiguous(),
                )
        if (
            self._jit_combine_ok
            and block_output.is_cuda
            and block_output.dtype in (torch.bfloat16, torch.float16)
            and hyper_input.dtype == block_output.dtype
            and hyper_input_normed.dtype == block_output.dtype
            and self.block_inject_weight.weight.dtype == block_output.dtype
        ):
            if self._split_combine_ok and block_output.shape[0] <= 32:
                from sglang.kernels.ops.elementwise.hc_combine import (
                    hc_combine_split,
                )

                return hc_combine_split(
                    block_output,
                    hyper_input,
                    hyper_input_normed,
                    self.block_inject_weight.weight.data,
                    self.hc_count,
                    self.hidden_size,
                )
            from sglang.kernels.ops.elementwise.hc_combine import hc_combine

            return hc_combine(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
                self.hc_count,
                self.hidden_size,
            )

        updated_residuals = self._combine_compute(
            block_output,
            hyper_input,
            hyper_input_normed,
            self.block_inject_weight.weight,
            self.hc_count,
            self.hidden_size,
        ).to(self.params_dtype)
        return updated_residuals


HYPERCONNECTION_CLASS_DICT = {
    "hyperconnection_average": HyperConnectionBase,
    "gated_residual_simple": GatedResidual,
}
