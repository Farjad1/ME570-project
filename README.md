# ME570 project: sparse pixel sensing for indoor depth

Question: how few depth measurements does an indoor RGB-D scene need, and does placement matter?
Depth is reconstructed with a linear POD basis and ridge regression, with pivoted-QR or random
pixel placement, on NYU Depth V2 (official test split, 554-frame report split). Segmentation,
object-stage, and masking experiments test whether sparse sensing helps downstream tasks.

Final report: `final-report.pdf` (and `final-report.docx`); rebuild both with `scripts/build_report.sh`. Full run reference: `docs/REFERENCE.md`.
Pre-declared experiment protocol and results: `docs/EXPERIMENTS.md`.

## Layout

- `scripts/`: all experiment, aggregation, table, and figure code (one script per experiment).
- `docs/`: experiment protocol (`EXPERIMENTS.md`) and reference table (`REFERENCE.md`).
- `data/results/`: CSV and JSON outputs and logs used in the report.
- `data/figures/`: figures used in the report.
- `data/manifests/`: split and frame-id files (test/tune/report splits, SUN frame list).
- `final-report.md`, `final-report.docx`, `final-report.pdf`: the report.

## Environment

Python 3 with numpy, scipy, h5py, torch, torchvision, matplotlib, Pillow, and opencv-python.
The runs used CPU only on macOS.

## Data (not in git; place as shown)

| Item | Location |
|---|---|
| NYU Depth V2 labeled (`.mat`) | `nyu_depth_v2_labeled.mat` at the project root |
| DFormer-Base NYUv2 weights | `data/models/dformer/NYUv2_DFormer_Base.pth` |
| Official DFormer code | `data/external/DFormer-main/` |
| SegFormer-B0 ADE20K weights | `data/models/segformer_b0_ade.pth` |
| SUN RGB-D (with 3D box metadata) | `data/raw/sunrgbd/` and `data/unpacked/sunrgbd/` |
| ADE20K validation set | `data/raw/ade20k/` |

Derived arrays (`data/fields*/`, `data/cache/`, `data/models/*.pt`, per-chunk `.npz`) are not in git.
Regenerate them with the scripts in `docs/REFERENCE.md`.

## Run

Each stage is listed with its scripts, commands, inputs, and outputs in `docs/REFERENCE.md`.
Start with the baseline (`scripts/dformer_eval.py`), then the stage scripts in any order, and finally
the depth-only pipeline in Stage 8. Table and figure generation is `scripts/final_tables.py` and
`scripts/stage_figures.py`.
