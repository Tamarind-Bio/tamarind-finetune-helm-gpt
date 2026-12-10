# HELM-GPT reward-guided finetuning (cyclic peptides): reinforcement learning of a small GPT against a reward, then serve the agent.
# Base image is public (Docker Hub). Ubuntu 22.04 ships Python 3.10, the version the built-in image used (a conda env).
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# torch 2.4.1 + cu124, as the built-in image.
RUN pip3 install --index-url https://download.pytorch.org/whl/cu124 torch==2.4.1

# rdkit==2022.9.5 is LOAD-BEARING (as in the built-in image): the permeability regressor (data/cpp/regression_rf.pkl) expects 2259 features =
# 2048 Morgan bits + 208 RDKit descriptors + 3 custom, and only the 2022.x series has len(Descriptors._descList) == 208. scikit-learn 1.2.2
# because the forest was pickled with 0.23.2 and 1.3 changed the tree node layout. numpy 1.x for both. Do not loosen any of them.
# The built-in image left the rest unpinned; these are exact versions that work with the three above.
RUN pip3 install "numpy==1.26.4" "pandas==2.0.3" "scikit-learn==1.2.2" "rdkit==2022.9.5" "xgboost==2.1.4" joblib \
    tqdm tensorboard==2.17.1 loguru easydict pyyaml biopython==1.83

# The SDK from a pinned commit of the public repo: PyPI 0.7.1 lacks tm.log_dataset and @tm.splitter.
RUN pip3 install https://github.com/Tamarind-Bio/tamarind-cli/archive/554fe2fa18afdbae9002a812851482837d033a8c.tar.gz

# The permeability-tuned prior, the two reward regressors and the monomer library, from the public upstream at a pinned commit with
# sha256 checks, baked OUTSIDE /app (uploaded source replaces /app; the run has no network). The upstream code opens them by
# CWD-relative path, so train.py and predictor.py run with this directory as CWD (helm_env.py).
ENV HELM_GPT_HOME=/opt/helm-gpt
COPY dev/bake_data.py /tmp/bake_data.py
RUN python3 /tmp/bake_data.py /opt/helm-gpt && rm /tmp/bake_data.py

WORKDIR /app
COPY . /app
