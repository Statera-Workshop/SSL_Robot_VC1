# SSL_Robot_VC1

<!-- registry:begin (Physical AI Model Taxonomy & Registry v1.3, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `representation.feature_embedding` |
| Learning paradigm (method) | self_supervised (MAE), original training |
| weights_origin | public |
| evidence_level | not_applicable (inference only, not a TrainingRun) |
| S verdict | **pass** (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 3).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | public pretrained weights, inference only |
| Data | Crop36 at 224 px (linear probe, 36 classes) |
| Verdict | **pass** - loads, stable output, probe above random-init |
| Metric | linear-probe top-1 (36 classes) = **0.8748** (reference: chance / trivial baseline = 0.7177) |
| Compute | 0.044 GPU-h on one RTX 4090, seed 777 |


## Notes

public weights, inference only; embedding 768-d; repeated-input identical True; probe 10000 train / 6699 test crops at 224 px; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/ssl_robot.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/ssl_robot.py --model vc1
python - <<'EOF'
import json; print(json.load(open("runs/ssl_vc1/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
