"""Where the baked HELM-GPT data lives, and the working-directory rule the upstream code needs.

Upstream HELM-GPT opens its data by CWD-relative paths: utils/helm_utils.py reads data/prior/monomer_library.csv when it is IMPORTED,
and the scorers read data/cpp/regression_rf.pkl and data/kras_kd/kras_xgboost_reg.pkl each time they are built. The built-in tool ran
with CWD /opt/helm-gpt. The uploaded source replaces /app at run time, so the data is baked OUTSIDE /app (dev/bake_data.py, from the
public upstream at a pinned revision) and the code runs with that directory as CWD.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path

HELM_GPT_HOME = Path(os.environ.get("HELM_GPT_HOME", "/opt/helm-gpt"))
PRIOR_PT = "data/perm_prior/gpt_model_final_0.105.pt"  # permeability-tuned prior every finetune starts from (helm-gpt run-helm-gpt-finetune.sh:94)

# Files the code opens by relative path; checked up front so a broken image fails with a sentence, not a FileNotFoundError mid-import.
REQUIRED_DATA = (PRIOR_PT, "data/perm_prior/gpt_model_final_0.105.json", "data/prior/monomer_library.csv",
                 "data/cpp/regression_rf.pkl", "data/kras_kd/kras_xgboost_reg.pkl")


def check_data(home: Path | None = None) -> Path:
    home = Path(home or HELM_GPT_HOME)
    missing = [name for name in REQUIRED_DATA if not (home / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"HELM-GPT data missing under {home}: {missing}. It is baked into the image at build time (dev/bake_data.py); "
            "set HELM_GPT_HOME to a directory that holds it."
        )
    return home


@contextlib.contextmanager
def in_helm_home(home: Path | None = None):
    """Run with the baked data directory as the working directory (the upstream code's relative paths), then restore it."""
    home = check_data(home)
    previous = Path.cwd()
    os.chdir(home)
    try:
        yield home
    finally:
        os.chdir(previous)
