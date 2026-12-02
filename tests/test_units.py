"""Unit tests: the reward-flag assembly (run-helm-gpt-finetune.sh), the vendored-patch inventory, the settings declared for the platform."""

from __future__ import annotations

import json
import re

import pytest
from conftest import ROOT

import helm_tracking
import train as train_module


def _cfg(**kw):
    return train_module.JobConfig(**kw)


@pytest.mark.parametrize("task,expected", [("logp", (2.0, 5.0)), ("mw", (500.0, 1200.0)), ("tpsa", (70.0, 140.0))])
def test_descriptor_rewards_take_the_form_defaults_when_the_range_is_empty(task, expected):
    got = train_module.reward_arguments(_cfg(reward_task=task))
    assert (got["target_min"], got["target_max"]) == expected
    # a value the user set wins, the other end keeps its default
    got = train_module.reward_arguments(_cfg(reward_task=task, target_min=expected[0] - 1))
    assert (got["target_min"], got["target_max"]) == (expected[0] - 1, expected[1])


def test_single_preset_rewards_pass_no_extra_flags():
    for task in ("permeability", "kras_kd", "qed", "sa_score"):
        assert train_module.reward_arguments(_cfg(reward_task=task)) == {
            "task": task, "score_fns_arg": None, "score_weights_arg": None, "target_min": None, "target_max": None, "custom_script": None}


def test_multi_objective_drops_zero_weights_and_keeps_the_forms_order():
    weights = {"wPermeability": 1.0, "wKrasKd": 0.0, "wQed": 0.5, "wLogp": 0.0, "wTpsa": 0.25}
    got = train_module.reward_arguments(_cfg(reward_task="multi_objective", weights=weights))
    assert got["score_fns_arg"] == "permeability,qed,tpsa" and got["score_weights_arg"] == "1.0,0.5,0.25"


def test_multi_objective_with_every_weight_zero_is_refused():
    with pytest.raises(ValueError, match="at least one non-zero weight"):
        train_module.reward_arguments(_cfg(reward_task="multi_objective", weights={"wQed": 0.0}))


def test_custom_reward_needs_its_file(tmp_path):
    with pytest.raises(ValueError, match="customRewardScript"):
        train_module.reward_arguments(_cfg(reward_task="custom"))
    with pytest.raises(ValueError, match="customRewardScript"):
        train_module.reward_arguments(_cfg(reward_task="custom", custom_script=str(tmp_path / "missing.py")))


def test_settings_from_the_environment(monkeypatch):
    monkeypatch.setenv("rewardTask", "multi_objective")
    monkeypatch.setenv("wQed", "0.5")
    monkeypatch.setenv("targetMin", "None")  # an unset optional input can arrive as the string "None"
    hp = {"nSteps": 50, "sigma": 60, "batchSize": 64, "maxLen": 140, "lossType": "reinvent_cpl", "alpha": 1.0, "lr": 1e-4}
    cfg = train_module.JobConfig.from_environment(hp)
    assert cfg.reward_task == "multi_objective" and cfg.weights["wQed"] == 0.5 and cfg.weights["wPermeability"] == 0.0
    assert cfg.target_min is None
    monkeypatch.setenv("rewardTask", "nonsense")
    with pytest.raises(ValueError, match="rewardTask must be one of"):
        train_module.JobConfig.from_environment(hp)


def test_the_form_defaults_are_the_built_in_forms():
    """job_settings.js helm-gpt-finetune: the declared settings keep names, defaults and bounds, except `task` (a reserved name)."""
    import ast

    tree = ast.parse((ROOT / "train.py").read_text())
    decorator = next(d for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main" for d in n.decorator_list)
    hyper = next(k.value for k in decorator.keywords if k.arg == "hyperparameters")
    declared = {k.value: [ast.literal_eval(a) for a in v.args] for k, v in zip(hyper.keys, hyper.values)}
    assert declared == {"nSteps": [500, 50, 3000], "sigma": [60, 1, 500], "batchSize": [64, 1, 256], "maxLen": [140, 10, 200],
                        "lossType": ["reinvent_cpl", ["reinvent", "cpl", "reinvent_cpl"]], "alpha": [1.0, 0, 10], "lr": [0.0001, 0.000001, 0.01]}
    config = json.loads((ROOT / "config.json").read_text())
    names = {i["name"] for i in config["inputs"]}
    assert "task" not in names and "rewardTask" in names  # platform rule: a predictor tool may not name an input `task`
    assert {i["name"]: i["default"] for i in config["inputs"] if "default" in i and i["name"].startswith("w")} == {
        "wPermeability": 1, "wKrasKd": 0, "wQed": 1, "wLogp": 0, "wMw": 0, "wTpsa": 0, "wSaScore": 0}


def test_the_vendored_trainer_differs_from_upstream_only_at_the_marked_sites():
    text = (ROOT / "agent" / "agent_trainer.py").read_text()
    assert len(re.findall(r"_TM\.on_(step|checkpoint)\(", text)) == 3  # one per step, two checkpoint sites
    patch = (ROOT / "third_party" / "agent_trainer.py.tamarind-patch.diff").read_text()
    added = [line for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++")]
    assert all("TAMARIND" in line or "_TM" in line or "Vendored from" in line for line in added), added
    assert not [line for line in patch.splitlines() if line.startswith("-") and not line.startswith("---")]


def test_hooks_do_nothing_until_a_tracker_is_installed():
    hooks = helm_tracking.Hooks()
    hooks.on_step(0, 1.0, [1.0], ["qed"], 0.5, 8)
    boom = type("Boom", (), {"on_step": lambda self, *a: (_ for _ in ()).throw(RuntimeError("x"))})()
    hooks.install(boom)
    hooks.on_step(0, 1.0, [1.0], ["qed"], 0.5, 8)  # a failing tracker never ends a training run


def test_the_objective_is_the_trailing_mean_of_the_last_ten_step_rewards(monkeypatch):
    """train/avg_score smooths the per-step mean reward over a window of 10; rewards here vary, so a raw value would not pass."""
    import tm_track  # noqa: PLC0415

    logged = []
    monkeypatch.setattr(tm_track, "log", lambda metrics, step=None, prefix="": logged.append((step, dict(metrics))))
    tracker = helm_tracking.Tracker(sidecar={})
    rewards = [0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6, 0.5, 0.0, 1.0, 0.25]
    for step, reward in enumerate(rewards):
        tracker.on_step(step, reward, [reward], ["qed"], 0.5, 8)
    for (shown, metrics), i in zip(logged, range(len(rewards))):
        window = rewards[max(0, i - 9): i + 1]
        assert shown == i + 1
        assert metrics["train/avg_score"] == pytest.approx(sum(window) / len(window))
        assert metrics["train/avg_score_step"] == rewards[i] and metrics["train/raw_qed"] == rewards[i]
