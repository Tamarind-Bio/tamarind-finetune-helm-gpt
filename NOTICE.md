# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

The files Tamarind wrote in this repository are under the same licence as the project this tool ports, a verbatim copy of `third_party/HELM-GPT-LICENSE-MIT.txt` in the root `LICENSE`. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| HELM-GPT (charlesxu90/helm-gpt) | MIT | https://github.com/charlesxu90/helm-gpt | vendored; licence text in `third_party/HELM-GPT-LICENSE-MIT.txt` |
| CycPeptMPDB (data behind the permeability random forest) | UNVERIFIED (the upstream repository's MIT does not cover a third-party database) | CycPeptMPDB | OPEN |
