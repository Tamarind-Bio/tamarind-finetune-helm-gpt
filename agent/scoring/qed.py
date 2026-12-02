# Vendored from tamarind-tools-helm-gpt @ b6bf37ad3a (MIT; charlesxu90/helm-gpt a145be297a plus Tamarind additions): agent/scoring/qed.py
import warnings
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import QED
from agent.scoring.transformation import TransformFunction
from agent.scoring.permeability import get_smi_from_helms

rdBase.DisableLog('rdApp.error')
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=UserWarning)


class QEDReward:
    """QED drug-likeness (Bickerton 2012). Range [0, 1]; higher = more drug-like.
    Sigmoid transform peaks above 0.7; rejected macrocycles score 0."""

    def __init__(self):
        self.trans_fn = TransformFunction('sigmoid', 0.3, 0.9, params={'k': 2.})

    def __call__(self, helm_seqs: list):
        raw = self.get_scores(helm_seqs)
        transformed = self.trans_fn(raw)
        return transformed, raw

    def get_scores(self, helm_seqs: list):
        scores = np.zeros(len(helm_seqs), dtype=np.float32)
        valid_smiles, valid_idxes = get_smi_from_helms(helm_seqs)
        for idx, smi in zip(valid_idxes, valid_smiles):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            try:
                scores[idx] = QED.qed(mol)
            except Exception:
                pass
        return scores
