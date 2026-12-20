from __future__ import annotations

import logging
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, cast

import torch
import os as _os
import sys as _sys
_GFX928_MOE = None
if _os.environ.get("QWEN4_GFX928_NATIVE_MOE", "1") == "1":
    _ext_dir = "/work/ext_build"
    if _os.path.isdir(_ext_dir):
        if _ext_dir not in _sys.path:
            _sys.path.insert(0, _ext_dir)
        try:
            import gfx928_int8_moe as _GFX928_MOE
            print("[QWEN4-GFX928] Loaded native sdot4 INT8 MoE kernel (M<=8 fast path)", flush=True)
        except Exception as _e:
            print(f"[QWEN4-GFX928] Failed to load gfx928_int8_moe: {_e}", flush=True)
            _GFX928_MOE = None


_GFX928_MOE_V2 = None
import os as _os_m2
if _os_m2.environ.get('QWEN4_GFX928_NATIVE_MOE', '0') == '1':
    try:
        import importlib.util as _ilu_m2
        _so_m2 = '/work/ext_build_moe_v2_r21/gfx928_int8_moe_v2_r21.so'
        if _os_m2.path.exists(_so_m2):
            _sp_m2 = _ilu_m2.spec_from_file_location('gfx928_int8_moe_v2_r21', _so_m2)
            _md_m2 = _ilu_m2.module_from_spec(_sp_m2)
            _sp_m2.loader.exec_module(_md_m2)
            _GFX928_MOE_V2 = _md_m2
            print('[R21] Loaded Wave64-parallel-bucket MoE v2_r21 gfx928_int8_moe_v2_r21.so (M=2..8)', flush=True)
    except Exception as _em2:
        print(f'[R12] moe v2 err: {_em2}', flush=True)
_GFX928_MOE_V3 = None
if _os_m2.environ.get('QWEN4_GFX928_NATIVE_MOE', '0') == '1':
    try:
        import importlib.util as _ilu_m3
        _so_m3 = '/work/ext_build_moe_v3_fb_r24/gfx928_int8_moe_v3_fb_r24.so'
        if _os_m2.path.exists(_so_m3):
            _sp_m3 = _ilu_m3.spec_from_file_location('gfx928_int8_moe_v3_fb_r24', _so_m3)
            _md_m3 = _ilu_m3.module_from_spec(_sp_m3)
            _sp_m3.loader.exec_module(_md_m3)
            _GFX928_MOE_V3 = _md_m3
            print('[R21] Loaded Wave64-parallel-bucket MoE v3_fb_r21 gfx928_int8_moe_v3_fb_r24.so (M=9..64)', flush=True)
    except Exception as _em3:
        print(f'[R14] moe v3 err: {_em3}', flush=True)



_GFX928_MOE_R21_M1 = None
if _os_m2.environ.get('QWEN4_GFX928_NATIVE_MOE', '0') == '1':
    try:
        _so_r21 = '/work/ext_build_moe_r21/gfx928_int8_moe_r21.so'
        if _os_m2.path.exists(_so_r21):
            _sp_r21 = _ilu_m3.spec_from_file_location('gfx928_int8_moe_r21', _so_r21)
            _md_r21 = _ilu_m3.module_from_spec(_sp_r21)
            _sp_r21.loader.exec_module(_md_r21)
            _GFX928_MOE_R21_M1 = _md_r21
            print('[R21] Loaded zero-bucket LDS+sub32 MoE r21 gfx928_int8_moe_r21.so (M=1, 1.50x)', flush=True)
    except Exception as _er21:
        print(f'[R21] moe r21 err: {_er21}', flush=True)

_GFX928_MOE_V4 = None
if _os_m2.environ.get('QWEN4_GFX928_NATIVE_MOE', '0') == '1' and _os_m2.environ.get('QWEN4_GFX928_MOE_V4', '1') == '1':
    try:
        import importlib.util as _ilu_m4
        for _so_m4 in (
            '/work/ext_build_moe_v4_r39/gfx928_int8_moe_v4_r39.so',
            '/r39/build/gfx928_int8_moe_v4_r39/gfx928_int8_moe_v4_r39.so',
        ):
            if _os_m2.path.exists(_so_m4):
                _sp_m4 = _ilu_m4.spec_from_file_location('gfx928_int8_moe_v4_r39', _so_m4)
                _md_m4 = _ilu_m4.module_from_spec(_sp_m4)
                _sp_m4.loader.exec_module(_md_m4)
                _GFX928_MOE_V4 = _md_m4
                print(f'[R39] Loaded adaptive dual-path MoE v4 {_so_m4} (M=1..96)', flush=True)
                break
    except Exception as _em4:
        print(f'[R39] moe v4 err: {_em4}', flush=True)

from torch.nn.parameter import Parameter

from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8
from sglang.srt.layers.amx_utils import (
    CPUQuantMethod,
    _amx_process_weight_after_loading,
)
from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
from sglang.srt.layers.parameter import ChannelQuantScaleParameter, ModelWeightParameter
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.compressed_tensors.utils import should_ignore_layer
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.utils import (
    cpu_has_amx_support,
    is_cpu,
    is_cuda,
    is_host_cpu_arm64,
    set_weight_attrs,
    use_intel_amx_backend,
)
from sglang.srt.utils.patch_torch import register_fake_if_exists

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput

_is_cuda = is_cuda()
_is_cpu_amx_available = cpu_has_amx_support()
_is_cpu = is_cpu()
_is_cpu_arm64 = is_host_cpu_arm64()

if _is_cuda:
    from sgl_kernel import int8_scaled_mm

    @register_fake_if_exists("sgl_kernel::int8_scaled_mm")
    def _int8_scaled_mm_abstract(
        mat_a,
        mat_b,
        scales_a,
        scales_b,
        out_dtype,
        bias=None,
    ):
        M = mat_a.shape[-2]
        N = mat_b.shape[-1]
        return mat_a.new_empty((M, N), dtype=out_dtype)


logger = logging.getLogger(__name__)


class W8A8Int8Config(QuantizationConfig):
    """Config class for W8A8 Quantization.

    - Weight: static, per-channel, symmetric
    - Activation: dynamic, per-token, symmetric
    """

    def __init__(self, quant_config: Dict[str, Any] = {}):
        super().__init__()
        self.quant_description = quant_config
        self.is_dynamic = quant_config.get("is_dynamic", False)
        ignore = cast(List[str], quant_config.get("ignore", []))
        self.ignore = ignore if ignore is not None else []
        packed_modules_mapping = quant_config.get("packed_modules_mapping", {})
        self.packed_modules_mapping = (
            packed_modules_mapping if packed_modules_mapping is not None else {}
        )

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 75

    @classmethod
    def get_name(self) -> str:
        return "w8a8_int8"

    @classmethod
    def get_config_filenames(cls) -> List[str]:
        filenames = []
        return filenames

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> W8A8Int8Config:
        return cls(config)

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        if isinstance(layer, LinearBase):
            if should_ignore_layer(
                prefix, ignore=self.ignore, fused_mapping=self.packed_modules_mapping
            ):
                return UnquantizedLinearMethod()
            return W8A8Int8LinearMethod(self)
        elif isinstance(layer, FusedMoE):
            if should_ignore_layer(
                prefix, ignore=self.ignore, fused_mapping=self.packed_modules_mapping
            ):
                return None
            return W8A8Int8MoEMethod(self)
        return None

    def is_layer_skipped(
        self, prefix: str, fused_mapping: Mapping[str, List[str]] = MappingProxyType({})
    ):
        # adapted from vllm.model_executor.layers.quantization.utils.quant_utils.is_layer_skipped
        proj_name = prefix.split(".")[-1]
        if proj_name in fused_mapping:
            shard_prefixes = [
                prefix.replace(proj_name, shard_proj_name)
                for shard_proj_name in fused_mapping[proj_name]
            ]

            is_skipped = None
            for shard_prefix in shard_prefixes:
                is_shard_skipped = (
                    self.quant_description[shard_prefix + ".weight"] == "FLOAT"
                )

                if is_skipped is None:
                    is_skipped = is_shard_skipped
                elif is_shard_skipped != is_skipped:
                    raise ValueError(
                        f"Detected some but not all shards of {prefix} "
                        "are quantized. All shards of fused layers "
                        "to have the same precision."
                    )
        else:
            is_skipped = self.quant_description[prefix + ".weight"] == "FLOAT"

        assert is_skipped is not None
        return is_skipped

    def get_scaled_act_names(self) -> List[str]:
        return []


class W8A8Int8LinearMethod(LinearMethodBase):
    def __init__(self, quantization_config: W8A8Int8Config):
        self.quantization_config = quantization_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if _is_cpu:
            if _is_cpu_amx_available:
                _amx_process_weight_after_loading(layer, ["weight"])
            elif _is_cpu_arm64:
                layer.weight = Parameter(layer.weight.data, requires_grad=False)
            else:
                assert False, "W8A8Int8LinearMethod on CPU only works on AMX or Arm64"
        else:
            layer.weight = Parameter(layer.weight.t(), requires_grad=False)
        layer.weight_scale = Parameter(layer.weight_scale.data, requires_grad=False)

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):

        weight_loader = extra_weight_attrs.get("weight_loader")
        self.logical_widths = output_partition_sizes

        weight = ModelWeightParameter(
            data=torch.empty(
                sum(output_partition_sizes), input_size_per_partition, dtype=torch.int8
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        weight_scale = ChannelQuantScaleParameter(
            data=torch.empty((sum(output_partition_sizes), 1), dtype=torch.float32),
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ):
        if use_intel_amx_backend(layer) or _is_cpu_arm64:
            return torch.ops.sgl_kernel.int8_scaled_mm_with_quant(
                x,
                layer.weight,
                layer.weight_scale,
                bias,
                x.dtype,
                True,  # is_vnni
            )
        x_q, x_scale = per_token_quant_int8(x)

        x_q_2d = x_q.view(-1, x_q.shape[-1])
        x_scale_2d = x_scale.view(-1, x_scale.shape[-1])
        output_shape = [*x_q.shape[:-1], layer.weight.shape[1]]

        output = int8_scaled_mm(
            x_q_2d,
            layer.weight,
            x_scale_2d,
            layer.weight_scale,
            out_dtype=x.dtype,
            bias=bias,
        )

        return output.view(output_shape)


class W8A8Int8MoEMethod(FusedMoEMethodBase):
    """MoE method for INT8.
    Supports loading INT8 checkpoints with static weight scale and
    dynamic/static activation scale.
    Also supports loading quantized FP16/BF16 model checkpoints with dynamic
    activation scaling. The weight scaling factor will be initialized after
    the model weights are loaded.
    Args:
        quant_config: The quantization config.
    """

    def __init__(self, quant_config: W8A8Int8Config):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        # WEIGHTS
        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size,
                dtype=torch.int8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                dtype=torch.int8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        w13_weight_scale = torch.nn.Parameter(
            torch.ones(
                num_experts, 2 * intermediate_size_per_partition, 1, dtype=torch.float32
            ),
            requires_grad=False,
        )
        w2_weight_scale = torch.nn.Parameter(
            torch.ones(num_experts, hidden_size, 1, dtype=torch.float32),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        layer.register_parameter("w2_weight_scale", w2_weight_scale)

        extra_weight_attrs.update(
            {"quant_method": FusedMoeWeightScaleSupported.CHANNEL.value}
        )

        set_weight_attrs(w13_weight_scale, extra_weight_attrs)
        set_weight_attrs(w2_weight_scale, extra_weight_attrs)

        w13_input_scale = None
        layer.register_parameter("w13_input_scale", w13_input_scale)

        w2_input_scale = None
        layer.register_parameter("w2_input_scale", w2_input_scale)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if _is_cpu_amx_available:
            _amx_process_weight_after_loading(layer, ["w13_weight", "w2_weight"])
        else:
            layer.w13_weight = Parameter(layer.w13_weight, requires_grad=False)
            layer.w2_weight = Parameter(layer.w2_weight, requires_grad=False)
        layer.w13_weight_scale = Parameter(
            layer.w13_weight_scale.data, requires_grad=False
        )
        layer.w2_weight_scale = Parameter(
            layer.w2_weight_scale.data, requires_grad=False
        )

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        self.runner = MoeRunner(MoeRunnerBackend.TRITON, moe_runner_config)

    def get_triton_quant_info(self, layer: torch.nn.Module) -> TritonMoeQuantInfo:
        return TritonMoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            use_int8_w8a8=True,
            per_channel_quant=True,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            a13_scale=layer.w13_input_scale,
            a2_scale=layer.w2_input_scale,
        )

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> torch.Tensor:
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output

        if use_intel_amx_backend(layer) or _is_cpu_arm64:
            from sglang.srt.layers.moe.topk import apply_topk_weights_cpu

            topk_weights, topk_ids, _ = topk_output
            topk_ids = topk_ids.int()
            x, topk_weights = apply_topk_weights_cpu(
                self.moe_runner_config.apply_router_weight_on_input, topk_weights, x
            )
            output = torch.ops.sgl_kernel.fused_experts_cpu(
                x,
                layer.w13_weight,
                layer.w2_weight,
                topk_weights,
                topk_ids,
                False,  # inplace See [Note] inplace should be False in fused_experts.
                CPUQuantMethod.INT8_W8A8,
                layer.w13_weight_scale,  # w1_scale
                layer.w2_weight_scale,  # w2_scale
                None,  # w1_zp
                None,  # w2_zp
                None,  # block_size
                None,  # w1 bias
                None,  # w3 bias
                None,  # alpha
                None,  # limit
                True,  # is_vnni
                self.moe_runner_config.activation,  # activation
            )
            return StandardCombineInput(hidden_states=output)

        _max_native_m = 96 if _GFX928_MOE_V4 is not None else 64
        if (
            (_GFX928_MOE_V4 is not None or _GFX928_MOE is not None)
            and x.dtype == torch.bfloat16
            and 1 <= x.shape[0] <= _max_native_m
            and x.shape[1] == 2048
            and layer.w2_weight.shape[2] == 512
            and not self.moe_runner_config.apply_router_weight_on_input
            and self.moe_runner_config.activation == "silu"
            and (
                self.moe_runner_config.routed_scaling_factor is None
                or self.moe_runner_config.routed_scaling_factor == 1.0
            )
        ):
            topk_weights, topk_ids, _ = topk_output
            if _GFX928_MOE_V4 is not None and x.shape[0] >= 2:
                output = _GFX928_MOE_V4.forward_bf16(
                    x, layer.w13_weight, layer.w13_weight_scale,
                    layer.w2_weight, layer.w2_weight_scale, topk_ids, topk_weights,
                )
            elif _GFX928_MOE_V3 is not None and x.shape[0] >= 9:
                output = _GFX928_MOE_V3.forward_bf16(
                    x, layer.w13_weight, layer.w13_weight_scale,
                    layer.w2_weight, layer.w2_weight_scale, topk_ids, topk_weights,
                )
            elif _GFX928_MOE_V2 is not None and x.shape[0] >= 2:
                output = _GFX928_MOE_V2.forward_bf16(
                    x, layer.w13_weight, layer.w13_weight_scale,
                    layer.w2_weight, layer.w2_weight_scale, topk_ids, topk_weights,
                )
            elif _GFX928_MOE_R21_M1 is not None:
                output = _GFX928_MOE_R21_M1.forward_bf16(
                    x, layer.w13_weight, layer.w13_weight_scale,
                    layer.w2_weight, layer.w2_weight_scale, topk_ids, topk_weights,
                )
            else:
                output = _GFX928_MOE.forward_bf16(
                    x, layer.w13_weight, layer.w13_weight_scale,
                    layer.w2_weight, layer.w2_weight_scale, topk_ids, topk_weights,
                )
            return StandardCombineInput(hidden_states=output)

        quant_info = self.get_triton_quant_info(layer)
        return self.runner.run(dispatch_output, quant_info)
