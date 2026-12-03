"""Shared fixtures. The smoke tests run the REAL code path (the vendored HELM-GPT trainer with the real permeability prior, the real
reward regressors and monomer library, tm.checkpoint, the SDK's predictor runner) on a CPU in seconds. Nothing is stubbed except
device and size: a handful of RL steps with a small batch on CPU instead of 500 steps on a GPU.

The 5 data files (about 48 MB: prior weights, the two regressors, the monomer library) are downloaded from the public upstream at the
pinned commit with dev/bake_data.py, exactly as the Docker build does, into a cache next to the tests (set HELM_GPT_HOME to reuse
a directory that already holds them). Nothing here is committed. One stand-in: torch.load defaults to the CPU (see run_dir).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("torch")
pytest.importorskip("rdkit")


@pytest.fixture(scope="session")
def helm_home() -> Path:
    import helm_env

    configured = os.environ.get("HELM_GPT_HOME")
    home = Path(configured) if configured else Path(tempfile.gettempdir()) / "tamarind-finetune-helm-gpt-data"
    import importlib.util

    spec = importlib.util.spec_from_file_location("bake_data", ROOT / "dev" / "bake_data.py")
    bake = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bake)
    try:
        bake.main([str(home)])
    except Exception as exc:  # noqa: BLE001 - offline: the data tests cannot run
        pytest.skip(f"cannot fetch the HELM-GPT data files ({type(exc).__name__}: {exc})")
    helm_env.check_data(home)
    return home


def configure_platform(monkeypatch, directory: Path, home: Path) -> Path:
    """Make this process look like a platform training run writing into `directory`."""
    import torch

    import helm_env

    directory.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(helm_env, "HELM_GPT_HOME", home)
    # Stand-in: the baked prior was saved from CUDA tensors and upstream's train_agent loads it with a map_location that returns None
    # (load_gpt_model(..., copy_to_cpu=False): "keep the saved device"), which only works where a GPU exists. On a CPU-only machine
    # fall back to the CPU storage whenever that map_location declines to place one.
    original_load = torch.load

    def cpu_load(f, map_location=None, *args, **kwargs):
        if map_location is None:
            map_location = "cpu"
        elif callable(map_location):
            placer = map_location

            def map_location(storage, location):
                placed = placer(storage, location)
                return storage if placed is None else placed
        return original_load(f, map_location, *args, **kwargs)

    monkeypatch.setattr(torch, "load", cpu_load)
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(directory))
    monkeypatch.setenv("TAMARIND_METRICS_FILE", str(directory / "metrics.jsonl"))
    monkeypatch.delenv("TAMARIND_HYPERPARAMETERS", raising=False)
    monkeypatch.delenv("TAMARIND_ARTIFACT_DIR", raising=False)
    from tamarind.finetune import runtime

    monkeypatch.setattr(runtime, "_managed", [])
    monkeypatch.setattr(runtime, "_next_index", 0)
    return directory


@pytest.fixture
def run_dir(tmp_path, monkeypatch, helm_home):
    """A fresh platform-style run directory; the SDK writes metrics.jsonl and checkpoints.jsonl here."""
    return configure_platform(monkeypatch, tmp_path / "run", helm_home)
