"""Tracking hooks for the vendored HELM-GPT agent trainer.

`agent/agent_trainer.py` (vendored, see third_party/agent_trainer.py.tamarind-patch.diff) calls `HOOKS` at four marked sites. `HOOKS`
does nothing until `install()` gives it a Tracker, so the trainer behaves exactly like upstream outside this repo.

HELM-GPT is reinforcement learning against a reward: there is NO held-out data. What it reports is therefore a training signal:

  per step     train/avg_score        the mean reward of the step's batch, averaged over the last 10 steps (the OBJECTIVE; one
                                      step's mean is noisy: at most 64 unique sequences)
               train/avg_score_step   the trainer's own per-step "Avg score", unsmoothed
               train/raw_<goal>       the mean of each reward component before weighting (the trainer's TensorBoard scalar of that name)
               train/loss             the step's loss (computed upstream, never logged there)
               train/unique           how many unique sequences the batch had (duplicates are removed before scoring)
  checkpoint   every time the trainer saves a model (every 100 steps and the end), the objective's value at that step.
"""

from __future__ import annotations

import shutil
import sys
from collections import deque
from pathlib import Path

import tm_track

WINDOW = 10
OBJECTIVE = "train/avg_score"


def _warn(message: str) -> None:
    print(f"[helm_tracking] {message}", file=sys.stderr, flush=True)


class Hooks:
    """What the vendored trainer calls. A no-op until a Tracker is installed; a hook never raises into training."""

    def __init__(self) -> None:
        self.impl = None

    def install(self, impl) -> None:
        self.impl = impl

    def uninstall(self) -> None:
        self.impl = None

    def _call(self, name: str, *args) -> None:
        if self.impl is None:
            return
        try:
            getattr(self.impl, name)(*args)
        except Exception as exc:  # noqa: BLE001 - reporting must never end a training run
            _warn(f"{name} failed: {type(exc).__name__}: {exc}")

    def on_step(self, step, score, goals, names, loss, n_unique) -> None:
        self._call("on_step", step, score, goals, names, loss, n_unique)

    def on_checkpoint(self, step, save_dir, name) -> None:
        self._call("on_checkpoint", step, save_dir, name)


HOOKS = Hooks()


def write_bundle(save_dir, name: str, destination: Path) -> None:
    """The complete artifact generate.py needs: the weights AND the architecture json beside them, both named checkpoint_best.*
    (the built-in copies Agent_final_* to these names, run-helm-gpt-finetune.sh:104-115). generate.py always opens the json."""
    Path(destination).mkdir(parents=True, exist_ok=True)
    for suffix in (".pt", ".json"):
        shutil.copy2(Path(save_dir) / f"{name}{suffix}", Path(destination) / f"checkpoint_best{suffix}")


class Tracker:
    def __init__(self, *, sidecar: dict, window: int = WINDOW) -> None:
        self.sidecar = dict(sidecar)
        self.scores: deque[float] = deque(maxlen=window)
        self.checkpoints = 0
        self.last_name: str | None = None
        self._current: tuple[int, dict[str, float]] | None = None

    def on_step(self, step, score, goals, names, loss, n_unique) -> None:
        self.scores.append(float(score))
        metrics = {
            OBJECTIVE: sum(self.scores) / len(self.scores),
            "train/avg_score_step": float(score),
            "train/loss": float(loss.detach().float().mean()) if hasattr(loss, "detach") else float(loss),
            "train/unique": int(n_unique),
        }
        for name, goal in zip(names, goals):
            metrics[f"train/raw_{tm_track.metric_name(name)}"] = float(goal)
        shown = step + 1  # the trainer's own TensorBoard step
        tm_track.log(metrics, step=shown)
        self._current = (shown, tm_track.numeric(metrics))

    def on_checkpoint(self, step, save_dir, name) -> None:
        self.last_name = name
        if self._current is None:
            return
        shown, metrics = self._current
        tm_track.save_checkpoint(shown, metrics, lambda path: write_bundle(save_dir, name, path), sidecar=self.sidecar)
        self.checkpoints += 1
