"""Moving source files must not invalidate saved experiment data."""
import importlib
import pickle
from pathlib import Path
import numpy as np
from src.data import Request,Outcome,Job,Carbon
from src.train import ROOT


def test_legacy_cache_module_names_still_load():
    legacy='sustainable_data_center_scheduling.data.contracts'
    assert importlib.import_module(legacy).Request is Request
    request=Request(1,86400,1,4,1,600,60,1000)
    outcome=Outcome(60,np.array([0.,60.]),np.array([1000.]),'estimated',86400,86460,'COMPLETED')
    job=Job(request,outcome)
    classes=(Request,Outcome,Job)
    old=[cls.__module__ for cls in classes]
    try:
        for cls in classes:cls.__module__=legacy
        serialized=pickle.dumps(job)
    finally:
        for cls,name in zip(classes,old):cls.__module__=name
    restored=pickle.loads(serialized)
    assert isinstance(restored,Job) and restored.request==request
    assert np.array_equal(restored.outcome.watts,outcome.watts)


def test_root_and_simple_entry_files():
    assert ROOT==Path(__file__).resolve().parents[1]
    assert (ROOT/'train.py').is_file()
    assert (ROOT/'config.json').is_file()
    assert (ROOT/'results').is_dir()
