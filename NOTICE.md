# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

The files Tamarind wrote in this repository are under the same licence as the project this tool ports, a verbatim copy of `third_party/Mol-1-LICENSE-Apache-2.0.txt` in the root `LICENSE`. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| Mol-1 (molence/Mol-1) | Apache-2.0 | https://github.com/molence/Mol-1 | licence text in `third_party/Mol-1-LICENSE-Apache-2.0.txt` |
| Mol-1 weights | Apache-2.0, assumed. Assumed the same as the tool's code (Kyle's rule, 2026-12-03: where no weights licence is stated, use the code's). Checked 2026-12-03: the repository README says Apache License 2.0 and its THIRD_PARTY_NOTICES.md has no separate weights terms (it notes data derived from upstream publishers, such as the CCD, stay under their terms) | https://github.com/molence/Mol-1 | weights; not stored in this repository. |
