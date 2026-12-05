"""Portable module launcher; supplies PyTorch's bundled OpenMP path on macOS.

Examples: python run.py v4.app; python run.py pytest tests -q
"""
import importlib.util,os,sys
from pathlib import Path

def main():
    if len(sys.argv)<2:raise SystemExit('Usage: python run.py v4.<module> [arguments] or python run.py pytest tests -q')
    env=os.environ.copy()
    if sys.platform=='darwin':
        spec=importlib.util.find_spec('torch')
        folder=Path(spec.origin).parent/'lib' if spec else None
        if folder and (folder/'libomp.dylib').exists():
            prior=env.get('DYLD_LIBRARY_PATH','')
            env['DYLD_LIBRARY_PATH']=str(folder)+(os.pathsep+prior if prior else '')
    env.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'.runtime/matplotlib'))
    Path(env['MPLCONFIGDIR']).mkdir(parents=True,exist_ok=True)
    os.execve(sys.executable,[sys.executable,'-m',*sys.argv[1:]],env)

if __name__=='__main__':main()
