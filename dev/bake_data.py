"""Download the HELM-GPT data files the code opens by relative path into one directory, from the public upstream at a pinned commit,
checking each file's sha256. Stdlib only. Run at image build time (network available) and by the tests.

usage: bake_data.py DEST_DIR
(Upstream charlesxu90/helm-gpt at a145be297a, MIT. The files are byte-identical to the ones the built-in tool's image carries: the git
blob ids match.)
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

COMMIT = "a145be297a86af6bd9d653a58637a0b42763874e"
FILES = {
    "data/perm_prior/gpt_model_final_0.105.pt": "600d330b3bb35d284c0356bfaf6d718d6cacca2e70c6aec65ff0f5758cac563a",
    "data/perm_prior/gpt_model_final_0.105.json": "5592665f6c041d6159fcde33f304c5aa0d4d101c1f9ae0e20b99473ec23f0518",
    "data/cpp/regression_rf.pkl": "277debac11efb709e9803224678e7c37832e647a0c512afbd006ad13ba0a822b",
    "data/kras_kd/kras_xgboost_reg.pkl": "bbdef8342266b5b8b9059c0b02beb7f83e58ac499caddebb07a53aa003ec7255",
    "data/prior/monomer_library.csv": "9f06fd088340d62c8e47df15ad86f8b536807b8176844e0ddd7bc9a861bd920d",
}


def main(argv: list[str]) -> int:
    dest = Path(argv[0])
    for name, expected in FILES.items():
        target = dest / name
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"https://raw.githubusercontent.com/charlesxu90/helm-gpt/{COMMIT}/{name}", timeout=120) as response:
            data = response.read()
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            raise SystemExit(f"{name}: sha256 {actual} != {expected}")
        target.write_bytes(data)
        print(f"baked {name} ({len(data)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
