"""HELM-GPT sampler for finetuned agents: serves the models train.py registers, with the behaviour of the built-in helm-gpt tool.

Port of tamarind-utils @ 902329d6f: tool_scripts/run-helm-gpt.sh and the HELM-GPT image's generate.py / model/sampler.py, run on a
FINETUNED agent. The built-in helm-gpt tool also runs with no model (the baked permeability prior): those base-model runs stay on that
tool; this predictor serves models trained by this repo only.

What the built-in does and this predictor keeps:
  * generate.py always opens the architecture json beside the weights, so checkpoint_best.json is part of the artifact.
  * sampling is seeded 42 at temperature 1.0 inside model/sampler.py, so the same model and settings give the same sequences every
    time, whatever nSamples; duplicates are kept (generate.py writes `sample_seqs`, not the unique list).
  * each HELM string becomes a cyclic-peptide SMILES with utils.helm_utils.get_cycpep_smi_from_helm; a failure gives an empty
    string, so the table stays row-aligned (run-helm-gpt.sh:30-47).
"""

from __future__ import annotations

import json
from pathlib import Path

import tamarind as tm

MODEL_FILE = "checkpoint_best.pt"
CONFIG_FILE = "checkpoint_best.json"
SIDECAR = "tamarind_sidecar.json"


def to_smiles(helm: str) -> str:
    from utils.helm_utils import get_cycpep_smi_from_helm

    try:
        return get_cycpep_smi_from_helm(helm)
    except Exception:  # noqa: BLE001 - upstream: rows that fail (unknown monomer, unresolvable cyclization) get an empty string
        return ""


@tm.predictor(
    gpu="T4",
    memory="12Gi",
    inputs=[
        {"name": "nSamples", "type": "number", "required": True, "default": 100, "lowerBound": 1, "upperBound": 10000,
         "displayName": "Number of Samples", "descr": "Number of macrocyclic peptide sequences to generate"},
        {"name": "maxLen", "type": "number", "default": 140, "lowerBound": 10, "upperBound": 200, "displayName": "Maximum Length",
         "descr": "Maximum residue count per generated peptide (HELM tokens)"},
        {"name": "batchSize", "type": "number", "default": 64, "lowerBound": 1, "upperBound": 256, "displayName": "Batch Size",
         "descr": "Sequences sampled per GPU batch during generation"},
    ],
    outputs={"seqs": "string", "smiles": "string"},
)
class HelmGptPredictor:
    def load(self, artifact_dir):
        """artifact_dir is the ONE registered directory: checkpoint_best.pt, checkpoint_best.json (the architecture) and the sidecar."""
        import torch

        import helm_env

        directory = Path(artifact_dir)
        weights, config = directory / MODEL_FILE, directory / CONFIG_FILE
        for needed in (weights, config):
            if not needed.is_file():
                raise FileNotFoundError(f"{needed.name} not found in {directory}: generate.py needs the weights and the architecture json")
        sidecar_path = directory / SIDECAR
        self.sidecar = json.loads(sidecar_path.read_text()) if sidecar_path.is_file() else {}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        with helm_env.in_helm_home():  # utils/helm_utils.py reads data/prior/monomer_library.csv when it is imported
            from model.model import load_gpt_model
            from utils import helm_utils  # noqa: F401

            self.model = load_gpt_model(config, weights, self.device, copy_to_cpu=True)

    def predict(self, inputs):
        from model.sampler import sample

        n_samples = int(float(inputs.get("nSamples") or 100))
        max_len = int(float(inputs.get("maxLen") or 140))
        batch_size = int(float(inputs.get("batchSize") or 64))
        sequences = sample(self.model, num_to_sample=n_samples, device=self.device, batch_size=batch_size, max_len=max_len)
        return [{"seqs": seq, "smiles": to_smiles(seq)} for seq in sequences]
