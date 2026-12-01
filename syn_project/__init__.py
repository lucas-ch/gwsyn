"""
Old module paths (syn_project.utils_attention, syn_project.train_ablation, ...) from before the
utils/ train/ data/ split. Some checkpoints pickle classes by their module path
(e.g. syn_project.utils_attention.AttentionTreeConfig in action_fast_bm0_* hyperparameters):
these aliases keep them loadable.
"""
import importlib
import importlib.abc
import importlib.util
import sys

_SUBPACKAGES = {"utils_": "utils", "train_": "train"}
_DATA_MODULES = {"create_dataset", "make_alignments", "run_status"}


def _new_name(old: str) -> str | None:
    prefix, _, name = old.partition(".")
    if prefix != __name__ or not name or "." in name:
        return None
    if name in _DATA_MODULES:
        return f"{__name__}.data.{name}"
    for start, folder in _SUBPACKAGES.items():
        if name.startswith(start):
            return f"{__name__}.{folder}.{name}"
    return None


class _MovedModuleFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if _new_name(fullname) is None:
            return None
        return importlib.util.spec_from_loader(fullname, self)

    def create_module(self, spec):
        module = importlib.import_module(_new_name(spec.name))
        self._spec = module.__spec__
        return module

    def exec_module(self, module):
        # The import system overwrote __spec__ with the old name's: put the real one back
        module.__spec__ = self._spec


if not any(isinstance(f, _MovedModuleFinder) for f in sys.meta_path):
    sys.meta_path.append(_MovedModuleFinder())
