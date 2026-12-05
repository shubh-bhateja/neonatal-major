"""Resolve the OpenMP runtime already shipped with the required PyTorch package on macOS."""
import ctypes,importlib.util,sys
from pathlib import Path

def prepare_native_runtime():
    if sys.platform=='darwin':
        spec=importlib.util.find_spec('torch')
        path=Path(spec.origin).parent/'lib/libomp.dylib' if spec else None
        if path and path.exists():ctypes.CDLL(str(path),mode=ctypes.RTLD_GLOBAL)
