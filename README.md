# HELM-GPT Reward-Guided Finetuning

Steer HELM-GPT, a small GPT that writes macrocyclic peptides as HELM strings, toward a reward by reinforcement learning, on Tamarind.
Pick a reward (cell permeability, KRAS binding, QED, LogP, molecular weight, TPSA, synthetic accessibility, a weighted mix, or your own
Python function), watch the reward and loss per step, and sample peptides from the trained agent. Open source; fork it to change the
training.

## What it trains

A copy of the permeability-tuned HELM-GPT prior (about 27 MB, 8 layers, 256 wide) is trained with REINFORCE-style updates: each step
samples a batch of peptides, scores them with the reward, and moves the agent toward high-scoring ones while staying close to the prior
(`sigma` sets how hard). There is **no input data file**: the reward is the data.

## Settings

Inputs

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `rewardTask` | dropdown | `permeability` | `permeability`, `kras_kd` (regressors baked into the image), `qed`, `sa_score`, `logp`, `mw`, `tpsa` (the last three peak inside a target range), `multi_objective`, `custom` |
| `targetMin`, `targetMax` | number | empty | `logp`, `mw`, `tpsa` only. Empty means logp 2 to 5, mw 500 to 1200, tpsa 70 to 140 |
| `wPermeability`, `wKrasKd`, `wQed`, `wLogp`, `wMw`, `wTpsa`, `wSaScore` | number 0 to 1 | 1, 0, 1, 0, 0, 0, 0 | `multi_objective` only. 0 drops the component; the rest are normalised to sum 1 |
| `customRewardScript` | file (.py) | none | `custom` only: a module exposing `score(helm_strings: list[str]) -> list[float]`. It runs inside the training job with the job's AWS credentials removed from its environment |

Hyperparameters (same names, defaults and bounds as the built-in `helm-gpt-finetune` form)

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `nSteps` | int, 50 to 3000 | 500 | REINFORCE iterations |
| `sigma` | int, 1 to 500 | 60 | Reward scale in the augmented likelihood |
| `batchSize` | int, 1 to 256 | 64 | Sequences sampled per step (duplicates are removed before scoring). `lossType=cpl` needs at least 2 (it compares pairs) |
| `maxLen` | int, 10 to 200 | 140 | Maximum peptide length in HELM tokens |
| `lossType` | choice | `reinvent_cpl` | `reinvent`, `cpl` or `reinvent_cpl` |
| `alpha` | float, 0 to 10 | 1.0 | Weight of the CPL term |
| `lr` | float, 1e-6 to 1e-2 | 1e-4 | Learning rate |

`rewardTask` is an input, not a hyperparameter: scores of different rewards are not comparable, so it must not be a sweep axis.
`customRewardScript` runs your Python in the training container.

## What it reports

**No held-out validation: ranked on the training signal.** Reinforcement learning has no validation set, so the objective is the reward the
agent is being trained on, `train/avg_score`, maximised. One step's mean reward is noisy (at most 64 unique sequences), so
`train/avg_score` is the **mean of the last 10 steps' rewards**; `train/avg_score_step` is the trainer's own unsmoothed per-step "Avg score".

Per step: `train/avg_score`, `train/avg_score_step`, `train/raw_<reward>` (each reward component before weighting), `train/loss`
(computed upstream but never logged there), `train/unique` (unique sequences in the batch).

Checkpoints: the trainer saves the agent every 100 steps and at the end; each save is recorded, and the one with the best
`train/avg_score` is registered. A high training reward says the agent learned to please the reward, not that its peptides are good:
reward hacking is possible, and the permeability and KRAS rewards are regressors with their own error. Evaluate the peptides before
trusting them. Nothing is logged to `tm.log_dataset`: there is no split.

## Serving the model

`@tm.predictor` (`predictor.py`): inputs `nSamples` (1 to 10000, default 100), `maxLen` (140), `batchSize` (64); output `predictions.csv`
with `seqs` (HELM strings, duplicates kept, one row per sample) and `smiles` (the cyclic-peptide SMILES of each, empty when the
conversion fails). Sampling is seeded 42 at temperature 1.0 inside the upstream sampler, so the same model and settings give the same
sequences every time (as the built-in tool does).

**Models trained by this tool only.** The built-in helm-gpt tool also runs with no model (the baked prior); those base-model runs stay on
that tool, this predictor needs a weights directory. The artifact holds `checkpoint_best.pt` and `checkpoint_best.json` (the
architecture, which `generate.py` always opens) plus `tamarind_sidecar.json`.

## Differences from the built-in Tamarind tool

Only what the platform forces or tracking needs:

- **`task` is renamed `rewardTask`.** A tool with a predictor may not declare an input or hyperparameter named `task`, `model`, `modelId`,
  `baseModel` or `trainingJob`: the platform reads a submit that sets one as attaching a finetuned model.
- **The registered model is the best checkpoint by trailing training reward, not the last step.** The built-in registers the final agent
  (`Agent_final_*`); here every save is a candidate and the best `train/avg_score` wins. The candidates are the same files the built-in
  writes. Because the reward is noisy and the agent can drift, this can pick an earlier step than the built-in would.
- **A single unique sequence no longer aborts the run.** The built-in tool crashed whenever one step had one unique sequence (`batchSize` 1, which its form allows, or every sample identical): `likelihood()` squeezed `(1, vocab)` to `(vocab,)` and the CPL loss could not split one regret into a pair. The squeeze is removed (identical for two or more sequences) and a CPL term with fewer than two sequences is zero, so `reinvent_cpl` trains on its REINVENT term for that step; `lossType=cpl` with `batchSize` 1 is refused up front. No run that completed on the built-in tool changes.
- **Reporting** (the point of this repo): the built-in registers no metric.
- The 500 to 3000 `step_<n>_aa_seqs.csv` tables and the TensorBoard events are kept in `training_output/` as before; the intermediate
  `Agent_*` weights are deleted at the end.
- Base image `nvidia/cuda:12.4.1-runtime-ubuntu22.04` with system Python 3.10 and exact pins (the built-in used a Miniforge Python 3.10 with
  mostly unpinned packages). The prior, the regressors and the monomer library are downloaded at build time from the public upstream at a
  pinned commit with sha256 checks instead of being committed here. Resources L40S / 24Gi / 4 CPU as the built-in; timeout 16 h (its default).

## Known defects, not fixed (a faithful port)

- The agent is always wrapped in `DataParallel`, even on one GPU (`agent_trainer.py:38, 59-60` upstream numbering).
- `sigma` is an integer in the trainer (`train_agent.py` upstream) but the built-in form allowed a fraction, which failed at argument parsing; it is an int here.
- `kras_ic50` exists in the trainer but is dead: the built-in form does not offer it and its data files are not in the upstream repository.
- The KRAS scorer raises when a batch contains no valid peptide (`np.concatenate` of an empty list in `agent/scoring/kras.py`'s fingerprint helper); the smoke tests hit it with `maxLen` 24 to 60 (most samples never reach an end token) and not at the default 140.
- The trainer keeps the autograd graph of the whole sampling loop (each step re-runs the growing prefix), so memory grows with `batchSize` and about the cube of `maxLen`: on a CPU, batch 8 at maxLen 140 peaks at 6 GB of RAM. The defaults (64 x 140) are the built-in's on an L40S; their GPU memory was not measured here.
- Every step rebuilds each reward object, so the permeability and KRAS regressors are unpickled again at each step (slow, as upstream).
- `custom` runs user code in the training container; the built-in stripped AWS environment variables only (not the instance metadata
  endpoint), and so does this port.
- The agent's initial weights are the permeability-tuned prior whatever the reward; REINFORCE is not seeded, so runs are not reproducible.

## Upstream and licences

- Code: charlesxu90/helm-gpt at `a145be297a86af6bd9d653a58637a0b42763874e`, **MIT** (`third_party/HELM-GPT-LICENSE-MIT.txt`). The vendored
  `agent/`, `model/`, `prior/`, `utils/` and `train_agent.py` are Tamarind's copy of it with its multi-objective, descriptor and custom rewards
  (header of each file names the source and pin).
- Data downloaded at build time from the same upstream commit (no copy in this repo): the prior (`gpt_model_final_0.105`), the permeability random
  forest trained on CycPeptMPDB, the KRAS XGBoost regressor, the monomer library. **The licence of CycPeptMPDB, which the permeability regressor
  derives from, is unverified**; the upstream repository's MIT licence does not settle it. Confirm before this repository or an image is made public.

## Develop locally (CPU, no Docker)

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match -r dev/requirements-ci.txt
.venv/bin/python -m pytest tests -q      # downloads about 48 MB of upstream data with sha256 checks
```

On an Apple-silicon Mac, `xgboost` needs `libomp`; importing torch first (as the trainer does) is enough for the tests. To check a run's output by hand:

```bash
python dev/check_conformance.py tamarind_run --objective train/avg_score:max --require-file tamarind_sidecar.json \
  --require-file checkpoint_best.pt --require-file checkpoint_best.json --source train.py predictor.py
```

`tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind finetuning repos and identical in each.
