# Vendored from tamarind-tools-helm-gpt @ b6bf37ad3a (MIT; charlesxu90/helm-gpt a145be297a plus Tamarind additions): agent/scoring/custom.py
"""Custom user-supplied reward. Dynamically loads a `score(helm_seqs) -> list[float]`
callable from a Python file and calls it per RL step.

Not sandboxed — the script runs with the tool container's privileges. Callers must
validate the upload source at ingest time.
"""
import importlib.util
import warnings
import numpy as np


class CustomScore:
    """Load a user Python module exposing `score(helm_strings: list[str]) -> list[float]`.

    Contract: score() takes a list of HELM notation strings and returns an iterable
    of floats of the same length. Values that fail (NaN, non-numeric, exception) are
    zeroed so a broken row doesn't crash the RL step.

    No transformation is applied; raw score IS transformed score. Users that need
    normalization to [0, 1] should apply it inside their own score().
    """

    def __init__(self, script_path: str):
        if not script_path:
            raise ValueError("CustomScore requires script_path")
        spec = importlib.util.spec_from_file_location("user_custom_reward", script_path)
        if spec is None or spec.loader is None:
            raise ValueError(f"Cannot load customRewardScript from {script_path!r}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fn = getattr(module, "score", None)
        if not callable(fn):
            raise ValueError(
                f"customRewardScript {script_path!r} must expose a callable "
                "`score(helm_strings: list[str]) -> list[float]`"
            )
        self._fn = fn

    def __call__(self, helm_seqs: list):
        n = len(helm_seqs)
        try:
            raw_out = self._fn(list(helm_seqs))
        except Exception as e:
            warnings.warn(f"CustomScore.score() raised: {e}; zeroing this step")
            zeros = np.zeros(n, dtype=np.float32)
            return zeros, zeros

        raw = np.zeros(n, dtype=np.float32)
        try:
            arr = np.asarray(list(raw_out), dtype=np.float32)
        except Exception as e:
            warnings.warn(f"CustomScore.score() returned non-numeric output: {e}; zeroing")
            return raw, raw

        if arr.shape != (n,):
            warnings.warn(
                f"CustomScore.score() returned shape {arr.shape}, expected ({n},); zeroing"
            )
            return raw, raw

        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return arr, arr
