"""Can a checkpoint be opened by this Python? Prints the Python version and, per file, the result.

Usage: python checkpoint_python_version_check.py CHECKPOINT [CHECKPOINT ...]
Loads like the evaluators do (torch.load, map_location="cpu", weights_only=False). On success it lists
any pathlib objects saved inside the checkpoint (outside the weights): their pickled class name depends
on the Python version that saved them (Python 3.13 writes pathlib._local, which 3.12 does not have).
"""
import pathlib
import sys

import torch


def paths_inside(value, where=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from paths_inside(item, f"{where}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from paths_inside(item, f"{where}[{index}]")
    elif isinstance(value, pathlib.PurePath):
        yield where, type(value).__name__


print(f"Python {sys.version.split()[0]}, torch {torch.__version__}")
for name in sys.argv[1:]:
    try:
        state = torch.load(name, map_location="cpu", weights_only=False)
    except Exception as error:  # report and go on with the next file
        print(f"{pathlib.Path(name).name}: FAILS: {type(error).__name__}: {error}")
        continue
    found = list(paths_inside({k: v for k, v in state.items() if k != "model"}))
    print(f"{pathlib.Path(name).name}: opens; step {state.get('step')}; pathlib objects inside: {found or 'none'}")
