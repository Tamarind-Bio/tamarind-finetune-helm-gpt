# Vendored from tamarind-tools-helm-gpt @ b6bf37ad3a (MIT; charlesxu90/helm-gpt a145be297a plus Tamarind additions): agent/scoring/sa_score.py
import os
import sys
import warnings
import numpy as np
from rdkit import Chem, rdBase, RDConfig
from agent.scoring.transformation import TransformFunction
from agent.scoring.permeability import get_smi_from_helms

rdBase.DisableLog('rdApp.error')
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# sascorer ships in rdkit Contrib (Ertl & Schuffenhauer 2009, BSD). RDConfig
# resolves the path across conda layouts; a raw sys.path append breaks when the
# conda env prefix moves.
_SA_PATH = os.path.join(RDConfig.RDContribDir, 'SA_Score')
if _SA_PATH not in sys.path:
    sys.path.append(_SA_PATH)
import sascorer  # noqa: E402


class SAScoreReward:
    """Synthetic accessibility (Ertl 2009). Raw score is 1 (easy) to 10 (hard);
    we reverse-sigmoid so the RL reward increases as synthesis gets easier."""

    def __init__(self):
        self.trans_fn = TransformFunction('rsigmoid', 2.0, 8.0, params={'k': 1.5})

    def __call__(self, helm_seqs: list):
        raw = self.get_scores(helm_seqs)
        transformed = self.trans_fn(raw)
        return transformed, raw

    def get_scores(self, helm_seqs: list):
        scores = np.full(len(helm_seqs), 10.0, dtype=np.float32)
        valid_smiles, valid_idxes = get_smi_from_helms(helm_seqs)
        for idx, smi in zip(valid_idxes, valid_smiles):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            try:
                scores[idx] = sascorer.calculateScore(mol)
            except Exception:
                pass
        return scores
