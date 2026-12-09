"""Run a script after mapping pathlib._local (pickles written by Python 3.13) onto Python 3.12's pathlib."""
import pathlib, runpy, sys, types
shim = types.ModuleType("pathlib._local"); shim.__dict__.update(pathlib.__dict__); sys.modules["pathlib._local"] = shim
script = sys.argv[1]; sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
