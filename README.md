# KÖZ AI — Endoscopic Image Analysis Research

KÖZ AI is an early-stage computer vision research project investigating pixel-level segmentation of gastrointestinal polyps. The goal is to develop a decision-support tool for endoscopists, not to replace clinical judgment.

**Research only. Not a medical device, not for patient care, diagnosis or treatment.**

## Current evidence

The public snapshot includes selected research code and aggregate results from the V14.4–V14.5 development experiments. The same 208 PolypGen C5 image–mask pairs (206 positive, 2 negative; 52 small-mask positive images) were evaluated at two input resolutions and two model configurations. The C5 data had already informed development, so this is a retrospective development comparison, **not** an untouched external or clinical validation set.

| Model | Resolution | Small-mask Dice | Small-mask IoU | Small zero-overlap failures |
|---|---:|---:|---:|---:|
| V8-R1 | 320 × 320 | 0.266743 | 0.189969 | 17/52 |
| V8-R1 | 512 × 512 | 0.376582 | 0.281162 | 6/52 |
| Balance | 320 × 320 | 0.300819 | 0.231178 | 21/52 |
| Balance | 512 × 512 | 0.389999 | 0.300566 | 9/52 |

The higher-resolution V8-R1 arm had fewer zero-overlap failures on this cohort. Balance at 512 reduced foreground on the two negative frames by 75,340 pixels but lost three small and seven total positive overlaps relative to V8-R1 at 512. V14.5 reproduced the 832 frame-level area/overlap records from V14.4.

These trade-offs inform future research. They do not establish sensitivity, specificity, clinical effectiveness or superiority to commercial systems.

## Repository contents

- `src/kozai/research/architecture.py` — actual V8-R1 model architecture; untrained when instantiated.
- `src/kozai/research/failure_analysis.py` — original native-mask spatial failure analysis, adapted to a standalone metrics module.
- `src/kozai/research/metrics.py` — binary mask counts, overlap scores and bounding boxes.
- `results/v145_aggregate.csv` — de-identified aggregate development results (no individual frame rows).
- `docs/RESEARCH.md` — study design, findings and limitations.
- `docs/SAFETY.md` — intended use and data safeguards.
- `tests/` and `examples/synthetic_demo.py` — reproducible checks using synthetic masks only.

## Run the software checks

Python 3.11 or newer is recommended.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python examples/synthetic_demo.py
```

The optional architecture definition requires compatible PyTorch and Torchvision installations when instantiated. The synthetic checks require neither trained weights nor patient data.

## Scope and next steps

This repository is a curated public snapshot, not the complete internal research platform or a deployed application. Model checkpoints, medical images, annotations, raw frame-level results and private research artifacts are intentionally excluded. Consequently, the numerical model results cannot be fully reproduced from this snapshot alone. Next priorities are a locked untouched holdout, clinician feedback, false-positive reduction, and supervised feasibility evaluation with appropriate approvals.

The project is led by its founder. No license granting reuse or redistribution of project code has been selected for this public snapshot; third-party dependencies retain their own licenses.
