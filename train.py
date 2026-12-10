"""HELM-GPT reward-guided finetuning: reinforcement learning of a cyclic-peptide GPT against a reward, reporting through tm_track.

Port of the built-in helm-gpt-finetune (tamarind-utils @ 902329d6f: tool_scripts/run-helm-gpt-finetune.sh, get_inputs.py
helm_gpt_finetune()), which runs `train_agent.py` of the HELM-GPT image. The trainer (charlesxu90/helm-gpt, MIT, with Tamarind's
multi-objective, descriptor and custom rewards) is vendored in agent/, model/, prior/, utils/ and train_agent.py and is called
in-process the way the wrapper calls it. The predictor is in predictor.py.

NO HELD-OUT DATA: this is reinforcement learning against a reward, so there is no validation set. Runs are ranked on the training
signal `train/avg_score` (see helm_tracking.py).
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import tamarind as tm

import tm_track

BASE_MODEL_NAME = "helm-gpt"  # what the built-in registers as baseModel (finetune_output_processor.py:1292-1296)
SIDECAR_FORMAT = "helm-gpt-finetune/1"
REWARD_TASKS = ["permeability", "kras_kd", "qed", "logp", "mw", "tpsa", "sa_score", "multi_objective", "custom"]
# The form's task-keyed defaults for the descriptor range rewards (job_settings.js: targetMin / targetMax `default` maps).
DESCRIPTOR_RANGES = {"logp": (2.0, 5.0), "mw": (500.0, 1200.0), "tpsa": (70.0, 140.0)}
# multi_objective: form field -> reward name (run-helm-gpt-finetune.sh:41-73); a weight of 0 drops the component
WEIGHT_INPUTS = [
    ("wPermeability", "permeability"), ("wKrasKd", "kras_kd"), ("wKrasIc50", "kras_ic50"), ("wQed", "qed"),
    ("wLogp", "logp"), ("wMw", "mw"), ("wTpsa", "tpsa"), ("wSaScore", "sa_score"),
]
AWS_CREDENTIAL_VARS = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_WEB_IDENTITY_TOKEN_FILE",
                       "AWS_ROLE_ARN", "AWS_ROLE_SESSION_NAME")


@tm.training_run(
    gpu="L40S",
    memory="24Gi",
    cpu=4,
    timeout_hours=16,
    hyperparameters={
        "nSteps": tm.Int(500, 50, 3000, description="REINFORCE iterations. More steps push harder toward the reward but cost more GPU time."),
        "sigma": tm.Int(60, 1, 500, description="Multiplier on the reward signal in the augmented likelihood. Higher = stronger policy push per step."),
        "batchSize": tm.Int(64, 1, 256, description="Sequences sampled per RL step."),
        "maxLen": tm.Int(140, 10, 200, description="Max residue count per sampled peptide during training."),
        "lossType": tm.Choice(
            "reinvent_cpl", ["reinvent", "cpl", "reinvent_cpl"],
            description="REINVENT (classic REINFORCE), CPL (contrastive preference learning), or the paper's default combined loss.",
            style="tabs",
        ),
        "alpha": tm.Float(1.0, 0, 10, description="Weight of the CPL term when Loss Type includes CPL. Ignored for pure REINVENT."),
        "lr": tm.Float(0.0001, 0.000001, 0.01, description="Adam optimizer learning rate. Lower for stability, higher for speed."),
    },
    objective=("train/avg_score", "max"),
    artifact="model",
    plots=[
        {"type": "curve", "metric": "train/avg_score"},
        {"type": "curve", "metric": "train/avg_score_step"},
        {"type": "curve", "metric": "train/loss"},
        {"type": "curve", "metric": "train/unique"},
        {"type": "distribution", "metric": "train/avg_score"},
        {"type": "scatter", "metric": "train/avg_score", "x": "sigma"},
        {"type": "scatter", "metric": "train/avg_score", "x": "lr"},
    ],
)
def main():
    hp = tm.hyperparameters()
    run_job(JobConfig.from_environment(hp))


def _env(name: str, default: str | None = None) -> str | None:
    """One job setting; an unset optional input can arrive as '', 'None' or 'null' (all mean absent)."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    text = raw.strip()
    return default if text in ("", "None", "null") else text


@dataclass
class JobConfig:
    reward_task: str = "permeability"
    n_steps: int = 500
    sigma: int = 60
    batch_size: int = 64
    max_len: int = 140
    loss_type: str = "reinvent_cpl"
    alpha: float = 1.0
    lr: float = 1e-4
    target_min: float | None = None
    target_max: float | None = None
    weights: dict = field(default_factory=dict)  # wX input name -> weight (multi_objective)
    custom_script: str | None = None
    save_per_n_steps: int = 100
    device: str | None = None  # None: cuda when there is one, as the built-in's --device cuda would
    work_dir: Path | None = None

    @classmethod
    def from_environment(cls, hp: dict) -> JobConfig:
        task = _env("rewardTask", "permeability")
        if task not in REWARD_TASKS:
            raise ValueError(f"rewardTask must be one of {REWARD_TASKS}, got {task!r}")

        def number(name):
            text = _env(name)
            return None if text is None else float(text)

        return cls(
            reward_task=task,
            n_steps=int(hp["nSteps"]), sigma=int(hp["sigma"]), batch_size=int(hp["batchSize"]), max_len=int(hp["maxLen"]),
            loss_type=str(hp["lossType"]), alpha=float(hp["alpha"]), lr=float(hp["lr"]),
            target_min=number("targetMin"), target_max=number("targetMax"),
            weights={name: float(_env(name, "0")) for name, _ in WEIGHT_INPUTS},
            custom_script=_env("customRewardScript"),
        )


def check_settings(cfg: JobConfig) -> None:
    """Refuse a setting that cannot train, before any GPU time is spent. Valid settings are untouched."""
    if cfg.loss_type == "cpl" and cfg.batch_size < 2:
        raise ValueError(
            "lossType=cpl compares pairs of sequences, so batchSize must be at least 2: with one sequence per step there is no "
            "pair and every update would be empty. Use batchSize >= 2, or lossType reinvent / reinvent_cpl."
        )


def reward_arguments(cfg: JobConfig) -> dict:
    """The reward flags run-helm-gpt-finetune.sh:30-79 assembles for train_agent.py, as keyword arguments of train_agent()."""
    out = {"task": cfg.reward_task, "score_fns_arg": None, "score_weights_arg": None, "target_min": None, "target_max": None,
           "custom_script": None}
    if cfg.reward_task == "custom":
        if not cfg.custom_script or not Path(cfg.custom_script).is_file():
            raise ValueError("rewardTask=custom requires the customRewardScript file (a .py exposing score(helm_strings) -> list[float]).")
        out["custom_script"] = cfg.custom_script
    elif cfg.reward_task == "multi_objective":
        # A zero weight drops the component; scoring_functions.py weight-normalizes what remains.
        active = [(name, cfg.weights.get(field_name, 0.0)) for field_name, name in WEIGHT_INPUTS]
        active = [(name, weight) for name, weight in active if weight > 0]
        if not active:
            raise ValueError("multi_objective needs at least one non-zero weight (" + ", ".join(n for n, _ in WEIGHT_INPUTS) + ")")
        out["score_fns_arg"] = ",".join(name for name, _ in active)
        out["score_weights_arg"] = ",".join(str(weight) for _, weight in active)
    elif cfg.reward_task in DESCRIPTOR_RANGES:
        low, high = DESCRIPTOR_RANGES[cfg.reward_task]
        out["target_min"] = low if cfg.target_min is None else cfg.target_min
        out["target_max"] = high if cfg.target_max is None else cfg.target_max
    return out


def run_job(cfg: JobConfig) -> Path:
    """Train the agent and leave the complete artifact where the platform registers it. Returns the trainer's output directory."""
    import helm_env
    import helm_tracking

    check_settings(cfg)
    work = cfg.work_dir or (tm.run_dir() / "training_output")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    reward = reward_arguments(cfg)
    if cfg.reward_task == "custom":
        # run-helm-gpt-finetune.sh:76-91: the user's reward script runs with the tool container's AWS credentials stripped.
        for name in AWS_CREDENTIAL_VARS:
            os.environ.pop(name, None)

    sidecar = {
        "format": SIDECAR_FORMAT,
        "baseModel": BASE_MODEL_NAME,
        "rewardTask": cfg.reward_task,
        "reward": {key: value for key, value in reward.items() if value is not None and key != "custom_script"},
        "hyperparameters": {"nSteps": cfg.n_steps, "sigma": cfg.sigma, "batchSize": cfg.batch_size, "maxLen": cfg.max_len,
                            "lossType": cfg.loss_type, "alpha": cfg.alpha, "lr": cfg.lr},
        # generate.py (the built-in helm-gpt tool) hard-codes seed 42 and temperature 1.0 (model/sampler.py:37); the predictor keeps them
        "sampling": {"seed": 42, "temperature": 1.0},
    }
    tm.base_model(BASE_MODEL_NAME)  # the permeability-tuned prior every run starts from (helm_env.PRIOR_PT)
    tracker = helm_tracking.Tracker(sidecar=sidecar)
    with helm_env.in_helm_home() as home:
        # Imported inside the working-directory context: utils/helm_utils.py reads data/prior/monomer_library.csv at import.
        import torch

        import train_agent as upstream

        device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
        helm_tracking.HOOKS.install(tracker)
        try:
            upstream.train_agent(
                str(home / helm_env.PRIOR_PT), None, output_dir=str(work), device=device, lr=cfg.lr, batch_size=cfg.batch_size,
                n_steps=cfg.n_steps, sigma=cfg.sigma, save_per_n_steps=cfg.save_per_n_steps, max_len=cfg.max_len,
                loss_type=cfg.loss_type, alpha=cfg.alpha, use_amp=True, **reward,
            )
        finally:
            helm_tracking.HOOKS.uninstall()

    finals = sorted(work.glob("Agent_final_*.pt"))
    if not finals:
        raise RuntimeError("train_agent did not produce Agent_final_*.pt")
    if not finals[0].with_suffix(".json").is_file():
        raise RuntimeError(f"train_agent produced {finals[0].name} but no sibling {finals[0].with_suffix('.json').name}")
    if tracker.checkpoints == 0:
        # No checkpoint was recorded: the platform registers the artifact directory, which must hold the complete artifact
        # (what run-helm-gpt-finetune.sh:104-115 copies to out/checkpoint_best.*).
        artifact = tm.artifact_dir()
        helm_tracking.write_bundle(work, finals[0].stem, artifact)
        tm_track.write_sidecar(artifact, sidecar)
        print(f"no checkpoint was recorded; wrote the final agent to {artifact}", flush=True)
    for leftover in list(work.glob("Agent_*.pt")) + list(work.glob("Agent_*.json")):
        leftover.unlink()  # the registered directory holds the chosen weights; the intermediate ones are 27 MB each
    return work


# The predictor is declared in predictor.py (the build reads decorators from every .py file).

if __name__ == "__main__":
    main()
