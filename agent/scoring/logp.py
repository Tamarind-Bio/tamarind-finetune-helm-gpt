# Vendored from tamarind-tools-helm-gpt @ b6bf37ad3a (MIT; charlesxu90/helm-gpt a145be297a plus Tamarind additions): agent/scoring/logp.py
import warnings
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors
from agent.scoring.transformation import TransformFunction
from agent.scoring.permeability import get_smi_from_helms

rdBase.DisableLog('rdApp.error')
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=UserWarning)


class LogPReward:
    """MolLogP lipophilicity (Wildman-Crippen). Double-sigmoid transform peaks
    inside [target_min, target_max]; rejected macrocycles score at low tail."""

    def __init__(self, target_min: float = 2.0, target_max: float = 5.0):
        self.trans_fn = TransformFunction(
            'dsigmoid', target_min, target_max, params={'k1': 1.5, 'k2': 1.5}
        )
        self.fallback = target_min - 5.0

    def __call__(self, helm_seqs: list):
        raw = self.get_scores(helm_seqs)
        transformed = self.trans_fn(raw)
        return transformed, raw

    def get_scores(self, helm_seqs: list):
        scores = np.full(len(helm_seqs), self.fallback, dtype=np.float32)
        valid_smiles, valid_idxes = get_smi_from_helms(helm_seqs)
        for idx, smi in zip(valid_idxes, valid_smiles):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            try:
                scores[idx] = Descriptors.MolLogP(mol)
            except Exception:
                pass
        return scores
