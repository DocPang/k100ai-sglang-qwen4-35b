import importlib.util
import os

_EXT = None
_SCALES = {}


def get_ext():
    global _EXT
    if _EXT is None:
        work_dir = os.environ.get("QWEN4_WORK_DIR", "/work")
        so_path = os.path.join(work_dir, "ext_build_int8_kv", "gfx928_int8_kv.so")
        if not os.path.exists(so_path):
            return None
        spec = importlib.util.spec_from_file_location("gfx928_int8_kv", so_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT = mod
    return _EXT


def register_scale(buf_tensor, scale_tensor):
    _SCALES[int(buf_tensor.data_ptr())] = scale_tensor


def get_scale(buf_tensor):
    return _SCALES.get(int(buf_tensor.data_ptr()), None)
