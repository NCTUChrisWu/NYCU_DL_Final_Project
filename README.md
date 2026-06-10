# BBox-Guided Object Addition with Diffusion-Based Image Editing

This repository contains the code, scripts, documentation, and evaluation results for an NYCU Deep Learning final project on controllable object addition.

Given a source image, a text instruction, and a user-specified bounding box, the goal is to generate an edited image where the requested object appears near the target bbox while preserving the original background.

## Project Overview

The project is built on top of the object-addition diffusion model:

```text
paint-by-inpaint/add-base
```

We compare four bbox-conditioning strategies:

| Strategy | Main Idea |
| --- | --- |
| A | Input-level bbox conditioning |
| B | BBox-weighted training loss and inference-time outside-bbox preservation |
| C | Single-channel ControlNet-style bbox conditioning |
| C+ | Two-channel inner/outer ControlNet-style bbox conditioning |

The experiments evaluate:

- In-domain performance on the PIPE test split.
- Cross-dataset generalization on the MagicBrush dev split.
- Fixed-location ablation for unseen bbox placement.
- BBox sweep visualizations for spatial controllability.

## Repository Structure

| Path | Description |
| --- | --- |
| `framework/sourcecode/` | Dataset loading, model code, training, inference, and evaluation |
| `scripts/` | Reproducible experiment runners |
| `DOC/` | Report draft, experiment guide, demo outline, packaging notes |
| `results/evaluation/` | Evaluation summaries and metric CSVs |
| `logs/` | Local runtime logs |
| `checkpoints/` | Local model checkpoints, not intended for GitHub |
| `data/` | Local dataset/cache files, not intended for GitHub |

Useful documentation:

```text
DOC/experiment_run_guide.md
DOC/final_presentation_report_draft.md
results/evaluation/evaluation_summary.md
```

## Environment Setup

Create the conda environment:

```bash
conda env create -n DL_Final -f framework/environment.yml
conda activate DL_Final
```

If the environment already exists:

```bash
conda env update -n DL_Final -f framework/environment.yml
```

The scripts use CUDA by default:

```text
DEVICE=cuda
```

## Datasets

Main dataset:

```text
paint-by-inpaint/PIPE
paint-by-inpaint/PIPE_Masks
```

Generalization dataset:

```text
osunlp/MagicBrush
```

For PIPE, object masks are matched by `(img_id, ann_id)` and converted into bounding boxes. For MagicBrush, the corrected pipeline derives the edit bbox from the difference between `source_img` and `mask_img`, with source-target difference as fallback.

Datasets are cached locally through Hugging Face and are not committed to GitHub.

## Checkpoints

Checkpoints are large and are not included in the repository.

Expected checkpoint layout:

```text
checkpoints/all_strategies_matched/
  strategy_a/
  strategy_b/
  strategy_c/
  strategy_cplus/
```

Important final checkpoint tags:

```text
final_epoch_0010_step_002560
```

## Running Experiments

### Main A/B/C/C+ Inference

Run full PIPE test inference from existing checkpoints:

```bash
RUN_TRAIN=0 INDICES=all MAX_EVAL_SAMPLES=0 \
conda run -n DL_Final bash scripts/run_all_strategies_train_infer.sh
```

Run only selected strategies:

```bash
RUN_TRAIN=0 STRATEGIES="c cplus" INDICES="0 1 2 3 4" \
conda run -n DL_Final bash scripts/run_all_strategies_train_infer.sh
```

### MagicBrush Generalization

Run full MagicBrush dev inference:

```bash
INDICES=all MAX_SAMPLES=0 NO_BASELINE=1 \
conda run -n DL_Final bash scripts/run_magicbrush_generalization.sh
```

### Fixed-Location Ablation

Run both C and C+ ablations:

```bash
MODE=both \
conda run -n DL_Final bash scripts/run_fixed_location_ablation.sh
```

### BBox Sweep / Final Demo

Generate bbox sweep visualizations:

```bash
SWEEP_MODES="corners small-corners" \
conda run -n DL_Final bash scripts/run_bbox_variation_grid_infer.sh
```

Keep individual source/target/output/info files for automatic evaluation:

```bash
KEEP_ONLY_GRID=0 SWEEP_MODES="corners small-corners" \
conda run -n DL_Final bash scripts/run_bbox_variation_grid_infer.sh
```

## Evaluation

The evaluator computes:

- Inside-bbox output-target L1/MSE.
- Outside-bbox output-source L1/MSE.
- Changed-region IoU with bbox.
- Changed-region inside-bbox ratio.
- Changed-region center distance to bbox center.
- Optional CLIP text-image similarity.
- Optional LPIPS perceptual distance.

Main PIPE evaluation with CLIP and LPIPS:

```bash
conda run -n DL_Final python framework/sourcecode/evaluate.py \
  --results-root results/all_strategies_matched \
  --output-csv results/evaluation/all_strategies_full_per_image_all_metrics.csv \
  --summary-csv results/evaluation/all_strategies_full_summary_all_metrics.csv \
  --enable-clip \
  --enable-lpips
```

MagicBrush corrected mask-diff evaluation:

```bash
conda run -n DL_Final python framework/sourcecode/evaluate.py \
  --results-root results/magicbrush_generalization_maskdiff \
  --output-csv results/evaluation/magicbrush_maskdiff_per_image_all_metrics.csv \
  --summary-csv results/evaluation/magicbrush_maskdiff_summary_all_metrics.csv \
  --enable-clip \
  --enable-lpips
```

If pretrained LPIPS backbone weights are unavailable, use:

```bash
--lpips-random-backbone
```

## Current Quantitative Summary

Clean PIPE full-test evaluation uses `pipe_test_0` to `pipe_test_751`, for 752 samples per strategy. Old pilot outputs `test_0/1/2` are excluded from the clean table.

| Strategy | Inside L1 ↓ | Outside L1 ↓ | CLIP ↑ | LPIPS Whole ↓ | Changed IoU ↑ | Inside Ratio ↑ | Center Dist ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.1638 | 0.0407 | 0.2488 | 0.1530 | 0.2001 | 0.3309 | 0.1540 |
| B | 0.1669 | 0.0040 | 0.2478 | 0.0823 | 0.3621 | 0.7566 | 0.0344 |
| C | 0.1834 | 0.0385 | 0.2520 | 0.1502 | 0.2647 | 0.4097 | 0.1383 |
| C+ | 0.1872 | 0.0350 | 0.2503 | 0.1422 | 0.2492 | 0.4136 | 0.1350 |

MagicBrush corrected full-dev evaluation uses 528 samples per strategy.

| Strategy | Inside L1 ↓ | Outside L1 ↓ | CLIP ↑ | LPIPS Whole ↓ | Changed IoU ↑ | Inside Ratio ↑ | Center Dist ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.3595 | 0.3514 | 0.2471 | 0.2111 | 0.5242 | 0.5745 | 0.1203 |
| B | 0.2933 | 0.0000 | 0.2422 | 0.1175 | 0.7422 | 1.0000 | 0.0196 |
| C | 0.1573 | 0.0500 | 0.2445 | 0.0504 | 0.2151 | 0.7599 | 0.1275 |
| C+ | 0.1605 | 0.0445 | 0.2412 | 0.0497 | 0.2200 | 0.7748 | 0.1119 |

Main takeaways:

- On PIPE, Strategy B gives the strongest spatial localization and background preservation.
- Strategy C has the highest CLIP text-image similarity on PIPE.
- On MagicBrush, C/C+ better match target edited images, while B remains the most conservative spatially constrained method.
- C+ gives a more balanced MagicBrush result than C on outside error, LPIPS, IoU, inside ratio, and center distance.

## Notes on Large Files

The following are local artifacts and should generally not be committed:

```text
data/
checkpoints/
full generated image folders under results/
runtime logs/
```

Small evaluation summaries and selected report assets may be committed when needed.

## License and Acknowledgements

This project uses public research datasets and pretrained diffusion components through Hugging Face, Diffusers, PyTorch, and related libraries. The project code is intended for academic coursework and reproducible experimentation.
