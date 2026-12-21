"""Run a project script without the model libraries installed (torch, transformers, ...).

paper/verify_paper.py and figures/make_figures_upgrade.py import experiment modules for their constants and stimulus
helpers; those modules load torch/transformers at import time but the verifier and the figures never call them.
This wrapper installs stand-in modules for those libraries and then runs the script.
Usage (repository root): PYTHONPATH=$PWD .venv/bin/python tools/run_without_model_libs.py paper/verify_paper.py [args]"""
import importlib.abc
import importlib.machinery
import runpy
import sys
import types

STUB = ("torch", "transformers", "accelerate", "bitsandbytes", "qwen_vl_utils", "torchvision", "einops", "timm")


class _Dummy:
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): return _Dummy()
    def __getattr__(self, k): return _Dummy()


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in STUB:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        m = types.ModuleType(spec.name)
        m.__path__ = []
        m.__getattr__ = lambda k: _Dummy
        return m

    def exec_module(self, module):
        pass


if __name__ == "__main__":
    sys.meta_path.insert(0, _Finder())
    sys.path.insert(0, ".")
    script, sys.argv = sys.argv[1], sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
