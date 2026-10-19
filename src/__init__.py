"""Five project modules, plus aliases for previously saved checkpoints.

Aliases below exist only in memory. They let old cached jobs/checkpoints load
after this layout change; there are no duplicate legacy source directories.
"""
import sys
from types import ModuleType
from . import data, model, environment


def _checkpoint_alias(name, module):
    parts = name.split(".")
    for depth in range(1, len(parts)):
        parent = ".".join(parts[:depth])
        if parent not in sys.modules:
            namespace = ModuleType(parent)
            namespace.__path__ = []
            sys.modules[parent] = namespace
        if depth > 1:
            setattr(sys.modules[".".join(parts[:depth-1])], parts[depth-1], sys.modules[parent])
    sys.modules[name] = module
    setattr(sys.modules[".".join(parts[:-1])], parts[-1], module)


for _name, _module in (
    ("sustainable_data_center_scheduling.data.contracts", data),
    ("sustainable_data_center_scheduling.data.prepare", data),
    ("sustainable_data_center_scheduling.models.d3qn", model),
    ("sustainable_data_center_scheduling.models.inference", model),
    ("sustainable_data_center_scheduling.training.environment", environment),
):
    _checkpoint_alias(_name, _module)
