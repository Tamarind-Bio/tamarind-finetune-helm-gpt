"""CPU smoke: the real RL loop and predictor on the real baked prior and regressors, the conformance checker, and the checks that tie
the predictor to the weights the trainer registered."""

from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import ROOT

import train as train_module

CHECKER = ROOT / "dev" / "check_conformance.py"
# checkpoints at trainer steps 2 and 4, then the final one at 5. Small on purpose: the trainer keeps the autograd graph of the whole
# sampling loop (every step re-runs the prefix), so memory grows with batch size and about the cube of maxLen: batch 8 at maxLen 140 peaks
# at 6 GB RSS on a CPU, more than a GitHub runner has.
FAST = {"n_steps": 6, "batch_size": 4, "max_len": 40, "save_per_n_steps": 2}


def _checker():
    spec = importlib.util.spec_from_file_location("check_conformance", CHECKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _registered_dir(run_dir: Path) -> Path:
    chosen = _checker().chosen_checkpoint(_jsonl(run_dir / "checkpoints.jsonl"), ("train/avg_score", "max"), run_dir)
    assert chosen is not None
    return Path(chosen[0])


@pytest.fixture(scope="module")
def trained(tmp_path_factory, helm_home):
    """One 6-step qed run (about a minute on a CPU) shared by the tests that read its output."""
    from conftest import configure_platform

    with pytest.MonkeyPatch.context() as monkeypatch:
        directory = configure_platform(monkeypatch, tmp_path_factory.mktemp("trained") / "run", helm_home)
        train_module.run_job(train_module.JobConfig(reward_task="qed", device="cpu", **FAST))
        yield directory


def test_training_reports_what_the_platform_reads(trained):
    out = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(trained), "--objective", "train/avg_score:max",
         "--require-file", "tamarind_sidecar.json", "--require-file", "checkpoint_best.pt", "--require-file", "checkpoint_best.json",
         "--source", "train.py", "predictor.py"],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert out.returncode == 0, out.stdout + out.stderr

    metrics = [m for m in _jsonl(trained / "metrics.jsonl") if "step" in m]
    assert [m["step"] for m in metrics] == [1, 2, 3, 4, 5, 6]
    for name in ("train/avg_score", "train/avg_score_step", "train/raw_qed", "train/loss", "train/unique"):
        assert all(name in m for m in metrics), name
    # train/avg_score is the trailing mean (window 10) of the per-step mean reward the trainer prints as "Avg score"
    # (test_units.py checks the window itself on rewards that vary; at this size every step can score the same constant)
    steps = [m["train/avg_score_step"] for m in metrics]
    for i, m in enumerate(metrics):
        assert m["train/avg_score"] == pytest.approx(sum(steps[max(0, i - 9): i + 1]) / len(steps[max(0, i - 9): i + 1]), abs=1e-6)


def test_every_trainer_save_is_a_complete_checkpoint_and_the_best_trailing_score_registers(trained):
    records = _jsonl(trained / "checkpoints.jsonl")
    assert sorted({r["step"] for r in records}) == [3, 5, 6]  # trainer steps 2 and 4 (step + 1), and the final step
    directory = _registered_dir(trained)
    best = max(records, key=lambda r: r["metrics"]["train/avg_score"])
    assert str(directory) == best["path"]
    # CONTRACT section 4: weights, the architecture json generate.py always opens, and the sidecar, in the one directory
    assert {p.name for p in directory.iterdir()} == {"checkpoint_best.pt", "checkpoint_best.json", "tamarind_sidecar.json"}
    assert json.loads((directory / "checkpoint_best.json").read_text()) == {
        "vocab_size": 76, "block_size": 202, "n_layer": 8, "n_head": 8, "n_embd": 256}
    sidecar = json.loads((directory / "tamarind_sidecar.json").read_text())
    assert sidecar["rewardTask"] == "qed" and sidecar["sampling"] == {"seed": 42, "temperature": 1.0}
    assert sidecar["baseModel"] == "helm-gpt" and sidecar["hyperparameters"]["nSteps"] == 6
    # intermediate Agent_* files are removed from the working tree (27 MB each); the per-step sequence tables stay
    work = trained / "training_output"
    assert not list(work.glob("Agent_*")) and len(list(work.glob("step_*_aa_seqs.csv"))) == 6


def test_predictor_serves_the_registered_agent(trained, tmp_path):
    import torch
    from tamarind.finetune import predict as sdk_predict

    import predictor

    directory = _registered_dir(trained)
    out = tmp_path / "predictions.csv"
    inputs = {"nSamples": 10, "maxLen": 24, "batchSize": 4}
    sdk_predict.run("predictor.py:HelmGptPredictor", weights_dir=directory, inputs=inputs, out=out)
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 10 and list(rows[0].keys()) == ["seqs", "smiles"]  # duplicates kept: one row per sample
    assert all(r["seqs"] for r in rows)
    # seeded sampling (model/sampler.py seed 42): the same model and settings give the same sequences every time
    again = tmp_path / "again.csv"
    sdk_predict.run("predictor.py:HelmGptPredictor", weights_dir=directory, inputs=inputs, out=again)
    assert [r["seqs"] for r in csv.DictReader(again.open())] == [r["seqs"] for r in rows]
    # the weights it sampled from are the registered ones, not the baked prior
    model = predictor.HelmGptPredictor()
    model.load(directory)
    registered = torch.load(directory / "checkpoint_best.pt", map_location="cpu")
    loaded = model.model.state_dict()
    assert all(torch.equal(loaded[k].cpu(), registered[k]) for k in registered)
    # the smiles column is the cyclic-peptide SMILES of the HELM string; a failed conversion is an empty cell, not a missing row
    assert predictor.to_smiles("PEPTIDE1{L.L.L.[dL].P.Y}$PEPTIDE1,PEPTIDE1,1:R1-6:R2$$$")  # a real conversion through rdkit and the monomer library
    assert not predictor.to_smiles("PEPTIDE1{NOT_A_MONOMER}$$$$")


def test_the_hook_failing_to_checkpoint_falls_back_to_the_artifact_directory(run_dir, monkeypatch):
    import tm_track

    def broken(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(tm_track, "save_checkpoint", broken)
    train_module.run_job(train_module.JobConfig(reward_task="qed", device="cpu", n_steps=3, batch_size=4, max_len=24))
    artifact = run_dir / "model"
    assert {p.name for p in artifact.iterdir()} == {"checkpoint_best.pt", "checkpoint_best.json", "tamarind_sidecar.json"}
    out = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run_dir), "--objective", "train/avg_score:max",
         "--require-file", "checkpoint_best.pt", "--require-file", "checkpoint_best.json"],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert out.returncode == 0, out.stdout


@pytest.mark.parametrize(
    "task,extra,check",
    [
        ("permeability", {}, "train/raw_permeability"),
        ("logp", {"target_min": 1.0, "target_max": 3.0}, "train/raw_logp"),
        ("multi_objective", {"weights": {"wPermeability": 1.0, "wQed": 0.5}}, "train/raw_qed"),
    ],
)
def test_each_reward_runs_against_the_baked_data(run_dir, task, extra, check):
    """permeability unpickles the real random forest; multi_objective builds its function and weight lists the way
    run-helm-gpt-finetune.sh does."""
    settings = {"n_steps": 3, "batch_size": 4, "max_len": 24, **extra}
    train_module.run_job(train_module.JobConfig(reward_task=task, device="cpu", **settings))
    metrics = [m for m in _jsonl(run_dir / "metrics.jsonl") if "step" in m]
    assert len(metrics) == 3 and all(check in m for m in metrics)


def test_custom_reward_script_runs_with_aws_credentials_removed(run_dir, tmp_path, monkeypatch):
    script = tmp_path / "reward.py"
    seen = tmp_path / "seen_credentials.txt"
    # the scorer swallows exceptions from a user script, so the script reports what it saw in a file
    script.write_text(
        "import os\n"
        "def score(helm_strings):\n"
        f"    open({str(seen)!r}, 'a').write(str('AWS_ACCESS_KEY_ID' in os.environ) + chr(10))\n"
        "    return [1.0 / (1 + len(s)) for s in helm_strings]\n"
    )
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAFAKEFAKEFAKEFAKE")
    train_module.run_job(train_module.JobConfig(reward_task="custom", custom_script=str(script), device="cpu", n_steps=3, batch_size=4, max_len=24))
    metrics = [m for m in _jsonl(run_dir / "metrics.jsonl") if "step" in m]
    assert len(metrics) == 3 and all("train/raw_custom" in m for m in metrics)
    assert seen.read_text().split() == ["False"] * 3  # called once per step, never with the job's AWS credentials in its environment


HELMS = [
    "PEPTIDE1{[ac].C.P.L.Y.I.S.Y.D.P.V.C.[-NH2]}$PEPTIDE1,PEPTIDE1,2:R3-12:R3$$$",
    "PEPTIDE1{[ac].R.R.C.P.L.Y.I.S.Y.D.P.V.C.R.R.[-NH2]}$PEPTIDE1,PEPTIDE1,4:R3-14:R3$$$",
]


# the raw score each scorer gives a peptide that does not convert to a molecule
INVALID_RAW = {"permeability.Permeability": -10.0, "kras.KRASInhibition": 5.0}


@pytest.mark.parametrize("scorer", sorted(INVALID_RAW))
def test_the_baked_regressors_score_real_peptides(helm_home, scorer):
    """The real pickled random forest (scikit-learn 1.2.2, rdkit 2022.9.5 descriptors) and XGBoost model, on peptides that convert to valid
    molecules. (A whole training run cannot cover kras_kd on a tiny CPU batch: a batch with no valid peptide crashes that scorer.)"""
    import importlib  # noqa: PLC0415

    import helm_env  # noqa: PLC0415

    module_name, class_name = scorer.split(".")
    with helm_env.in_helm_home(helm_home):
        module = importlib.import_module(f"agent.scoring.{module_name}")
        transformed, raw = getattr(module, class_name)()(HELMS + ["PEPTIDE1{NOT_A_MONOMER}$$$$"])
    assert len(raw) == 3 and all(0 <= t <= 1 for t in transformed)
    assert all(abs(r - INVALID_RAW[scorer]) > 1e-6 for r in raw[:2]), raw  # real peptides get a real score
    assert raw[2] == INVALID_RAW[scorer]  # the one that is not a molecule gets the sentinel


@pytest.mark.parametrize("loss_type", ["reinvent", "reinvent_cpl"])
def test_a_batch_of_one_trains_with_every_loss_that_allows_it(run_dir, loss_type):
    """Review findings (P1 x2): batchSize 1 (allowed by the form: lower bound 1) aborted in likelihood() and, with a CPL term, in _cpl_loss().
    One sequence per step: no pair for CPL (reinvent_cpl then trains on its REINVENT term alone)."""
    train_module.run_job(train_module.JobConfig(reward_task="qed", device="cpu", loss_type=loss_type, n_steps=2, batch_size=1, max_len=24))
    metrics = [m for m in _jsonl(run_dir / "metrics.jsonl") if "step" in m]
    assert [m["step"] for m in metrics] == [1, 2] and all(m["train/unique"] == 1 for m in metrics)
    assert all("train/loss" in m for m in metrics)
