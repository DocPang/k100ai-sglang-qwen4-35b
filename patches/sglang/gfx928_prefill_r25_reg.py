import importlib.util
import os

_EXT = None

def get_ext():
    global _EXT
    if _EXT is None:
        so_path = "/work/ext_build_prefill_r25/gfx928_prefill_r25.so"
        if not os.path.exists(so_path):
            return None
        spec = importlib.util.spec_from_file_location("gfx928_prefill_r25", so_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT = mod
    return _EXT
