"""Report which core packages are importable in the MEND clone environment.

Report-only check: no installation is attempted. Exit code is always 0.
"""
import importlib
import sys

print("python:", sys.version.split()[0], "|", sys.executable)
for name in ["anndata", "scanpy", "h5py", "torch"]:
    try:
        mod = importlib.import_module(name)
        print(f"OK      {name}=={getattr(mod, '__version__', 'unknown')}")
    except Exception as exc:  # report any import failure with its reason
        print(f"MISSING {name}  ({type(exc).__name__}: {exc})")
