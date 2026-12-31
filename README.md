# BlasFuseNet: supplementary code and analyses

Code availability for the manuscript *BlasFuseNet: A Dual-Branch CNN-Transformer Architecture for Human Blastocyst Grading Using Explainable AI* (Hiroshini K, Anagha Rajan, Iyappan Ramalakshmi Oviya).

## Read this first: what this repository is and is not

This repository holds the **supplementary analyses written for the peer-review revision**. It does **not** contain the trained BlasFuseNet weights, the original training log, or the study image list and split files.

- The supplementary experiments use **frozen ImageNet-21K ConvNeXt-Base and Swin-Base features** with small trainable fusion heads. They are *not* the end-to-end study model, and their numbers are not the manuscript's headline results (accuracy 68.75%, macro AUC 0.846).
- The public datasets are **not redistributed**. Download them from their original sources (see below) and respect their licences.
- Label mappings used here are stated in each script. For the Kromp data the mapping is a supplementary rule, not one defined by the dataset authors.
- `common/ablation_train_eval.py` was only dry-run tested (tiny random backbones, synthetic tensors). It has not been run on real data.

## Layout

| Folder | Content |
|---|---|
| `supp/` | S0–S4: Kromp metadata, frozen-feature extraction, five-configuration ablation (A–E) with statistics and calibration, Grad-CAM and Swin attention maps, effect of random versus grouped splitting. `netdef.py` defines the fusion heads. |
| `recon/` | R1–R4: audit of the Roboflow Embryo exports, feature extraction, combined Kromp + Roboflow experiments ("reconstruction" and "study-like"). |
| `common/` | Leakage audit (SHA-256, perceptual and difference hashes), metrics and statistics, XAI border-ratio metric, the end-to-end ablation template, and `verify_single_token_attention.py` (a check on the cross-attention design). |
| `figures/` | Script and image for the redrawn Fig. 1 (CSAF module). |
| `audit/` | Duplicate-group and leakage tables for the public Kromp data. |
| `outputs/` | Result tables, reports and figures produced by these scripts (CSV, JSON, PNG). Feature arrays and model checkpoints are excluded. |

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.13, PyTorch, timm and CPU only (4 cores). Rough run times on CPU: Kromp features about 25 min, Roboflow features about 35 min, ablation about 30 min, split comparisons about 35 min.

Run every script from the repository root. Put downloaded data in `data/` (or set `BFN_DATA=/path/to/data`).

## Data sources

1. **Kromp et al., human embryo images with Gardner annotations**: https://ndownloader.figshare.com/files/39348899 (unpack to `data/kromp/`).
2. **Roboflow "Embryo" COCO exports** (versions 9, 11, 12, 16 as used in the study collection): download from the Roboflow Universe project and unpack to `data/rf9c`, `data/rf11`, `data/rf12`, `data/rf`. Check the project's licence and annotation provenance before use.

## Reproducing the supplementary results

```bash
# Kromp experiments (S)
python supp/s0_build_kromp_meta.py
python supp/s1_extract_features.py
python supp/s2_ablation_stats.py
python supp/s3_xai.py
python supp/s4_leakage_effect.py

# Combined Kromp + Roboflow experiments (R); needs the S outputs
python recon/r1_build_index.py
python recon/r1b_roboflow_audit.py
python recon/r2_features.py
python recon/r3_experiment.py
python recon/r4_study_like.py
```

Outputs are written to `outputs/supp/` and `outputs/recon/`. Pretrained backbones (`convnext_base.fb_in22k`, `swin_base_patch4_window7_224.ms_in22k`) are downloaded by timm on first use. Seeds are set in the scripts; small numerical differences across hardware and library versions are expected.

## Running the study model

To produce study-model results, use `common/ablation_train_eval.py` as a template with the study image list, the fixed split files and the original training configuration. Those were not available when this repository was prepared.

## Citation

Please cite the manuscript once it is published. Add the DOI here.

## Licence

No licence has been chosen yet. Add a `LICENSE` file (for example MIT or Apache-2.0) before sharing publicly; without one, default copyright applies and others cannot legally reuse the code.
