# EyesOnPaper — Exam Cheating Detection (Data Slayer 4.0, team nokiest)

Binary classification of 1-second exam-room clips (30 JPEG frames, 640×360) as **normal (0)** or **cheat (1)**.
Training data: 416 videos (26 subjects × 8 behaviors × front/side camera). Metric: **F1-macro**.

| | Score |
|---|---|
| Private LB (final submission) | **0.8414** (rank 48 / 183) |
| Public LB (final submission) | 0.8332 |
| OOF CV, final ensemble (5-fold GroupKFold by subject, thr 0.43) | 0.8827 |

This repository holds the **pipeline code and the small model artifacts only**. Competition data, cached features,
predictions and annotation files are not included (see `.gitignore`).

## Pipeline (`notebooks/18c_final_pipeline.ipynb`)

Every test sequence is predicted independently from all 30 frames. The notebook skips any stage whose cached
outputs are attached as Kaggle inputs.

1. **Windows and folds** (`01_baseline_windows_folds`): train videos are resized to 640×360 + JPEG q95 to match test,
   cut into non-overlapping 30-frame windows (6,456 windows), 5-fold `GroupKFold` by subject.
2. **Labels:** 8 behavior classes from manual temporal annotation of the train videos, cheat segments merged across
   gaps ≤ 2.0 s and padded by 1.0 s. `P(cheat)` = sum of the 4 cheat-class probabilities.
3. **Branch F+HF+VM (weight 0.4)**, frozen feature extractors + MLP head:
   - **F**: DINOv2-B (448×252) global + 4 body-region features from YOLO11m-pose (`07`), RTMW whole-body keypoints (`09`)
   - **HF**: 224×224 crops of left hand, right hand and face → DINOv2-B CLS (`12`)
   - **VM**: VideoMAE-B (`MCG-NJU/videomae-base-finetuned-ssv2`), 2 clips (even/odd frames) (`15`)
   - Head: 2-layer MLP (256 hidden, 8 classes), AdamW + OneCycle, label smoothing 0.1, Gaussian input noise,
     input dropout; 5 folds × 3 seeds
4. **Branch Nico (weight 0.6)** (`nico_notebook1`, `nico_notebook3`): ConvNeXt-tiny (`convnext_tiny.in12k_ft_in1k`)
   fine-tuned end to end on 10-frame × 3 and 15-frame × 2 sub-clips (averaged = all 30 frames), blended 0.6/0.4
   with a LightGBM on YOLO11m-pose clip features.
5. **Fusion:** `0.6 · Nico + 0.4 · F+HF+VM`, predict cheat if `≥ 0.43` (weights and threshold chosen on OOF).

## Models

`models/` holds the artifacts small enough for git: `config.json` (final hyperparameters and library versions),
`model_pose_lgbm.txt` (pose LightGBM), `model_ensemble.pkl`, and the per-fold feature preprocessors
`FHFVM_mlp2_r2w_p10_prep_fold*.pkl`.

The neural network weights are too large for git and are attached to the GitHub Release instead:

| File | Count | Size each |
|---|---|---|
| `FHFVM_mlp2_r2w_p10_fold{0-4}_seed{0-2}.pt` (MLP head) | 15 | 36 MB |
| `model_cnx_t{10,15}_mr2w_fold{0-4}.pt` (ConvNeXt-tiny) | 10 | 111 MB |

## Reproducing

Run `notebooks/18c_final_pipeline.ipynb` on Kaggle (GPU T4 ×2, Internet on) with the `data-slayer-4` competition data
and the annotation dataset attached. With the cached outputs of notebooks 07, 09, 12, 15 and the two Nico notebooks
attached, the run takes about 16 minutes and reproduces the submitted `submission.csv` exactly (1515/1515).

## Team

- Mahesa (mahesa005): train-set temporal annotation, F+HF+VM branch (notebooks 01, 07, 09, 12, 15), final fusion notebook
- Nicholas (nicholaszefanya): ConvNeXt + pose LightGBM branch (`nico_notebook1`, `nico_notebook3`)
- Harfhan (harfhanridzky): early experiments

Pretrained weights belong to their authors; VideoMAE-B SSv2 is CC BY-NC 4.0.
