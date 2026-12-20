# LensRoad — DenseNet121 classification and RetinaNet detection

**Snapshot: 20 December 2026 · Windows / VS Code · paths relative to the LensRoad root**

Seven classification runs and error analysis are complete. The supplied RetinaNet checkpoint now runs locally. **Nothing needs resuming.** Adaptive ROI is an optional historical proposal, not an active task. No training is authorized by this handoff.

## Current scope and verified entry points

- Keep root DenseNet121 scripts, results/, results_finetuned/ and roi_experiment/ in place: the existing loaders and manifests depend on this layout. Keep the v13 COCO ZIP and its extracted train directory. The annotations contain detection boxes as well as polygons.
- Classification uses the original Python 3.12.10 installation under LocalAppData (TensorFlow 2.22.0), with dependencies in [requirements.txt](requirements.txt). The base environment still reports unrelated MediaPipe conflicts with NumPy and protobuf; do not downgrade working classifier dependencies to fix MediaPipe.
- Detection uses [predict.py](RetinaNet/predict.py), [its requirements](RetinaNet/requirements.txt) and the local .venv-retinanet interpreter. CPU torch 2.8.0, torchvision 0.23.0, NumPy 2.2.6 and Pillow 11.3.0. Evaluation additionally uses pycocotools 2.0.11 from PyPI. pip check passed. The supplied RetinaNet/best (1).pth is an epoch-12 Torchvision ResNet50 FPN v2 checkpoint; SHA-256 54d7acf42a2bfdecc30423fa677d71d23d5e3d258057d450a66baeaded1346ad. Class IDs 1–5 follow the DenseNet order below; 0 is background.
- Segmentation, YOLO, U-Net and SegFormer are outside the assignment. The segmentation_experiment directory (9,804 files) and .venv-seg-road (33,389 files) were moved intact to the sibling directory ../LensRoad_backup_20261220/. File counts and byte totals matched after moving. This is a local archive, not a runtime dependency. Virtual environments contain absolute paths; restore the original layout or recreate the environment from its archived dependency list if needed.

### Reproduce the post-cleanup checks (PowerShell from project root)

```powershell
$dense = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
$det = '.\.venv-retinanet\Scripts\python.exe'
$image = '.\results\_dataset\Multi-class Road-Surface Condition Dataset.v13i.coco-segmentation\train\108_jpg.rf.c30700172f27df1614f2b2bd3031a322.jpg'
& $det -B .\RetinaNet\predict.py $image
& $dense -B .\densenet121.py --predict $image --output results_finetuned
& $dense -B .\roi_experiment\predict.py .\roi_experiment\prepared_v2\crops\1924.png --model .\roi_experiment\resumed_roi_v1\final\all_roi\best.keras
& $dense -B .\roi_experiment\compare_finetuned.py
```

Image 990 (validation scene 515, annotation 1924) has one pothole. At the existing 0.25 threshold RetinaNet returned Potholes 95.25% (box IoU 0.851 against annotation) and an overlapping Open_Manhole 67.77% false positive. Both labels are visible in RetinaNet/results/20261220_205243_764289/; each interactive run writes new JPEG and JSON files. Historical full-image fine-tuning predicted Damaged_Asphalt 50.93% (incorrect); the final all-object classifier predicted Potholes 76.19% on the supplied crop. This is a functional check, not a benchmark. Do not tune thresholds using a single photo.

### RetinaNet audit — detection only

**Replay completed.** Local CPU precision and recall match the Kaggle export exactly. Absolute differences on the 0–1 scale were 3.47e-8 for AP50 and 3.57e-9 for AP50–95. The archived membership and metrics strongly support this reconstruction; no independent remote checksum was available. The SHA-256 of comma-joined test image IDs sorted lexicographically is e8bfa0150db1020ae273b2e19a4dabbe14ebe33c57c7523acec30d7c28676879.

Local outputs in `RetinaNet/results/audit_v1/`: REPORT.md, replay_summary.json, by_class.csv, test_manifest.csv, false_positives.csv, false_positives.jpg, per-image predictions/ and curves/ (overview and five separate plots). These outputs are ignored by Git. See [README](README.md) for class scores. Cracks have the weakest AP50 (3.00%); open manhole estimates rest on just 12 objects.

At the predetermined operating point, 669 FP occurred in 255 images; 37 scored ≥90%. Overlap bins: 306 partial (0.10–<0.50), 251 low (<0.10), 103 wrong class (≥0.50) and 9 same-class duplicates. Among wrong-class detections, 41 pothole boxes were labeled damaged asphalt and 23 the reverse. These count detections, not distinct objects. Review box extent and class definitions on validation before changing thresholds or suppression. No healthy-image false-positive rate can be inferred.

- [history.json](RetinaNet/history.json) and [test.json](RetinaNet/test.json) are directly under RetinaNet/. Fifteen sequential epochs; all metrics finite, in range and consistent with integer matched detections. Epoch 12 maximizes both validation mAP50–95 (15.1535%) and mAP50 (26.9958%), matching the checkpoint metadata. At epoch 12 validation precision/recall were 25.1534%/33.0645%. Training loss kept falling from 0.1622 to 0.1005 by epoch 15, but mAP50–95 ended at 12.7955%. This suggests overfitting or noisy validation, not proof of a specific cause. No validation loss was recorded.
- Kaggle test: box mAP50 28.1851%, mAP50–95 16.5308%, micro precision 21.4789%, recall 29.6117%. These imply 183 TP, 669 FP, 435 FN on 618 objects. Reported GPU inference 75.64 ms/image excluding loading, host transfer and five warmups. Do not conflate these with DenseNet121 accuracy or CPU latency.
- Local Downloads/LensRoad_RetinaNet.ipynb was inspected, not run. It loads existing image folders, not a newly randomized split. It specifies 20 epochs and exports best_epoch, while the provided history stops at 15 and test.json omits best_epoch. No stopping reason or exact executed notebook snapshot was provided. The files and weights support epoch 12; do not infer why the log ends.
- [replay.py](RetinaNet/replay.py) checks the original archived ZIP SHA-256, model SHA-256, all image/annotation IDs, splits, scene IDs, labels and per-image checksums against the authoritative manifests. The original archive is used only to reproduce the detector evaluation. Polygon extrema converted to float32 boxes match the notebook, not the rounded COCO bbox field. Split: train 2,521/5,065, validation 316/620, test 316/618 images/objects. The 316 test images cover 96 scene groups; no scene ID or exact hash crosses splits. This is not the historical 262-image or paired 254-image classification test. The Kaggle export itself contains no independent ID list or dataset hash.
- [score_replay.py](RetinaNet/score_replay.py) uses COCOeval bbox AP, score floor 0.001, 100 detections/image, all sizes. Micro and class P/R use score ≥0.25 and IoU ≥0.50. Test results are descriptive only. Keep tuning on validation and check genuinely healthy scenes separately.
- [lensroad_predict.py](lensroad_predict.py) provides a versioned JSON API and CLI. Use `& $dense -B .\lensroad_predict.py $image --task both` with the variables above. Full-image classification and detection are separate outputs, not a cascade. No output files are written. See [README](README.md) for interpreter overrides.

Reproduction from a fresh output tree (PowerShell, variables above). The plots and score tables use exclusive creation to preserve prior results. The replay can resume from completed per-image records. Do not run training or rerun the notebook.

```powershell
& $det -m pip install pycocotools==2.0.11
& $dense -B .\RetinaNet\plot_history.py
& $det -B .\RetinaNet\replay.py
& $det -B .\RetinaNet\score_replay.py
```

## Start here in a new chat

See [README.md](README.md) for installation. Dataset, model and report paths below refer to local artifacts excluded from Git. A fresh clone contains code and documentation, not completed runs. The local training interpreter was Python 3.12.10; the portable example uses a project virtual environment.

1. Read the [preprocessing audit](roi_experiment/quality_v1/VALIDATION_REPORT.md), `roi_experiment/approved_training_cached_v1/comparison_test.csv`, `roi_experiment/resumed_roi_v1/final/comparison_with_frozen.csv` and `roi_experiment/error_analysis_20261219_213709/review.html`. The audit's proposed 15-epoch configuration is historical; the actual ROI runs used a 30-epoch cap.
2. Preserve every original image, annotation, split, crop, script, model, log and report. Use new scripts under [roi_experiment/](roi_experiment/) and fresh, versioned output directories. Fail on an existing destination. Never regenerate splits to test a crop change.
3. Use training data for fitting and validation for decisions. The existing tests have already been reported. Do not use test examples, scores or failure patterns to set thresholds, select checkpoints or choose changes. Freeze the next protocol before any final test comparison.
4. If asked to proceed, prepare and audit the new crops first. Present validation previews and statistics for approval before training. Do not launch any old runner as a setup step.

## Environment and paths

Previously verified Python **3.12.10**, TensorFlow **2.22.0**, TensorFlow Keras. Other packages used: NumPy, pandas, Pillow, SciPy, scikit-learn and Matplotlib. Use the explicit interpreter, not an arbitrary PATH Python. Safe PowerShell environment check (no training):

```powershell
# Start in the repository root after following README.md setup.
$py = '.\.venv\Scripts\python.exe'
& $py -B -c "import sys, tensorflow as tf; print(sys.executable, sys.version); print(tf.__version__, tf.config.list_physical_devices())"
```

Paths below are relative to the project root. Some sandbox sessions deny access to the completed final reports. If that happens, request read-only access rather than replacing files or rerunning experiments.

| Resource | Location and role |
|---|---|
| Original export | `Multi-class Road-Surface Condition Dataset.v13i.coco-segmentation.zip` |
| Source images and polygons | `results/_dataset/Multi-class Road-Surface Condition Dataset.v13i.coco-segmentation/train/` and `results/_dataset/Multi-class Road-Surface Condition Dataset.v13i.coco-segmentation/train/_annotations.coco.json`. The export folder named train contains the entire source pool, not just the experiment's training split. |
| Historical full-image protocol | `results/split_manifest.csv`, `results/class_names.json`. Do not use this split for ROI experiments. |
| Scene grouping and original ROI crops | `roi_experiment/prepared_v2/`: `roi_experiment/prepared_v2/summary.json`, images.csv, objects.csv, near_duplicate_pairs.csv, review_elongated_boxes.csv, crop_previews.jpg and `roi_experiment/prepared_v2/crops/`. Pre-deduplication. |
| Authoritative scene/image assignments | `roi_experiment/quality_v1/images_deduplicated.csv` |
| Authoritative paired rows | `roi_experiment/quality_v1/paired_single_label.csv` |
| Authoritative complete object rows | `roi_experiment/quality_v1/objects_deduplicated.csv` |
| Quality evidence | `roi_experiment/quality_v1/report.json`, `roi_experiment/quality_v1/duplicate_decisions.csv`, `roi_experiment/quality_v1/elongated_review.html` |

**Path trap:** resolve each manifest's `filename` under the extracted source train directory and `crop` under **roi_experiment/prepared_v2**, not quality_v1. For example, `crops/1.png` is relative to prepared_v2. The loose CSVs and crops directly under roi_experiment and prepared_v1 are earlier iterations. Do not silently substitute them. [data.py](roi_experiment/data.py) hardcodes prepared_v2; its default load_frame reads the pre-deduplication objects.csv. Pass the validated frames explicitly and use a separate loader for future crops.

## Dataset and experimental units

- The export contains grayscale road imagery already resized to 640 × 640 and augmented variants. Resizing cannot restore original detail. No additional augmentation or repeated oversampling in the approved ROI runs.
- Before deduplication: 3,154 readable images, 6,304 annotations/crops. All matched source metadata, IDs, labels, boxes and reproduced crop pixels. This verifies the pipeline, **not** semantic label correctness.
- Seed 42; group normalized source names/variants, neighboring timestamped frames within 30 seconds, exact hashes and perceptual matches at Hamming distance ≤4 transitively. Before deduplication: 804 groups, largest 62 images, 1,048 timestamped images, 366 near-duplicate pairs. Zero observed cross-split scene, exact-hash or flagged near-pair crossings. Heuristics cannot prove scene independence without complete capture metadata.
- One identical training duplicate with matching annotation: keep image 1821, omit 3136 only from derived manifests. Final: **3,153 images, 6,303 objects**. Retain all 528 multi-class images (1,820 objects) in the all-object experiment.
- **Paired:** 2,625 single-label images. One full image vs one largest ground-truth annotation per identical image (annotation ID breaks ties). Same scene, label, row, weights and split. Metrics count images. **All-object:** every retained annotation, including multiple objects per scene. Metrics count objects. These are different populations.

Class IDs are the zero-based model indices, not necessarily the raw COCO category IDs. Preserve this order for probabilities, weights and confusion matrices.

| ID / label | Raw boxes | Paired train / val / test | All-object train / val / test | Balanced weight paired / all |
|---|---:|---:|---:|---:|
| 0 Cracks | 1,740 | 208 / 28 / 30 | 1,418 / 140 / 182 | 2.030 / 0.714 |
| 1 Damaged_Asphalt | 1,838 | 690 / 96 / 98 | 1,454 / 196 / 188 | 0.612 / 0.697 |
| 2 Open_Manhole | 126 | 96 / 6 / 10 | 100 / 14 / 12 | 4.398 / 10.130 |
| 3 Potholes | 1,326 | 543 / 70 / 66 | 1,047 / 134 / 144 | 0.778 / 0.968 |
| 4 Water_Filled_Potholes | 1,274 | 574 / 60 / 50 | 1,046 / 136 / 92 | 0.736 / 0.968 |
| **Total** | **6,304** | **2,111 / 260 / 254** | **5,065 / 620 / 618** | |

Current ROI recipe: COCO bbox [x,y,width,height], expand each side by 20% of its corresponding dimension, clip to the image, crop, preserve aspect ratio and center on a black 224 × 224 RGB PNG canvas. Polygons are review overlays, not input masks. At load time decode three channels, convert to grayscale then replicate to RGB, resize with padding to 224 × 224 and apply DenseNet preprocess_input once. Batch 16. Full-image paired mode uses the source instead of the crop.

## Completed experiments

Percentages below are for the validation-loss-selected checkpoint. P/R/F1 are unweighted class means on test. Epochs are one-based best / total run; historical raw CSV epoch counters start at zero.

| Experiment | Best / run | Best val loss | Val accuracy | Test n | Test accuracy | Macro P | Macro R | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical full image, frozen | 11 / 15 | 0.9914 | 53.03 | 262 | 51.91 | 59.77 | 56.73 | 57.55 |
| Historical full image, last 40 | 9 / 10 | 0.9385 | 58.33 | 262 | 53.44 | 58.72 | 57.87 | 57.87 |
| Paired full image, frozen | 30 / 30 | 1.1864 | 49.62 | 254 | 46.85 | 53.06 | 53.78 | 52.20 |
| Paired ROI, frozen | 29 / 30 | 1.0069 | 58.08 | 254 | 53.15 | 58.82 | 64.42 | 60.18 |
| All-object ROI, frozen | 30 / 30 | 0.9221 | 60.16 | 618 | 56.15 | 59.08 | 61.98 | 60.22 |
| Paired ROI, fine-tuned | 5 / 10 | 0.8851 | 66.15 | 254 | **59.06** | 63.60 | 65.76 | 64.04 |
| All-object ROI, fine-tuned | 7 / 12 | 0.8124 | 66.29 | 618 | **61.17** | 66.74 | 63.34 | 64.55 |

The historical split (2,099 / 264 / 262) is not a controlled comparison with the new split. Frozen ROI vs frozen full image on the same 254 images gained 6.30 percentage points. Fine-tuning added 5.91 points for paired ROI and 5.02 for all-object ROI versus their own frozen checkpoints. There is no fine-tuned paired full-image control. Do **not** interpret 61.17 vs 59.06 as proof that all-object training is better.

### Checkpoint map and training provenance

| Run | Selected model | Supporting results |
|---|---|---|
| Historical baseline | `results/densenet121_best.keras` | `results/metrics.json` |
| Historical fine-tune | `results_finetuned/densenet121_best.keras` | `results_finetuned/metrics.json`, `results_finetuned/training_log.csv` |
| Frozen paired full | `roi_experiment/approved_training_cached_v1/paired_full/best.keras` | `roi_experiment/approved_training_cached_v1/paired_full/` |
| Frozen paired ROI | `roi_experiment/approved_training_cached_v1/paired_roi/best.keras` | `roi_experiment/approved_training_cached_v1/paired_roi/` |
| Frozen all-object | `roi_experiment/approved_training_cached_v1/all_roi/best.keras` | `roi_experiment/approved_training_cached_v1/all_roi/` |
| Final paired ROI | `roi_experiment/resumed_roi_v1/final/paired_roi/best.keras` | `roi_experiment/resumed_roi_v1/final/paired_roi/training_curves.png` |
| Final all-object | `roi_experiment/resumed_roi_v1/final/all_roi/best.keras` | `roi_experiment/resumed_roi_v1/final/all_roi/training_curves.png` |

ROI run folders include training_log.csv, training_summary.json, training_curves.png and val_/test_ metrics JSON, classification report CSV and confusion matrix CSV/PNG. Load selected Keras models with compile=False for inference.

- Historical: Adam 1e-3 baseline, then Adam 1e-5 on the final 40 backbone layers excluding BatchNormalization, same original manifest and preprocessing.
- Frozen scene-aware runs: ImageNet DenseNet121, global average pooling, dropout 0.3, five-way softmax with L2 1e-4, Adam 1e-4. Deterministic backbone features cached after equivalence check. Durations including feature extraction: 180.3, 190.1 and 423.5 seconds respectively. The incomplete approved_training_v1 folder is not the reference.
- Both ROI stages: seed 42, sparse cross-entropy with training-only balanced weights N/(5 × class count), validation-loss selection, patience 5, maximum 30 epochs per stage. No test-based stopping.
- Partial fine-tuning: initialize from each corresponding frozen best model. Unfreeze conv5_block layers except BatchNormalization, earlier layers frozen. No feature cache. Explicit gradient checks, separate AdamW optimizers (backbone 1e-5, head 1e-4), weight decay 1e-4. Halve both rates after two validation-loss non-improvements.
- The first paired process stopped after epoch 4; exact cause was not established. `roi_experiment/fine_tuning_v1/` is **partial**. Paired resumed at 5 with network weights and history, unchanged rates and zero wait counters reconstructed from history; original AdamW moments were unavailable. Not bitwise equivalent to an uninterrupted run. Later epoch state lives in `roi_experiment/resumed_roi_v1/` under each experiment's epoch_NN directory. All-object followed. Use **final/**, not the last epoch, temporary report directories or the old epoch-4 model.

## Error analysis: what to carry forward

`roi_experiment/error_analysis_20261219_213709/` includes per-model, per-split predictions, class metrics, error and asphalt/pothole swap galleries, plus validation factor tables. All four confusion matrices were reproduced exactly. `roi_experiment/error_analysis_20261219_213709/paired_roi_val_errors.jpg` · `roi_experiment/error_analysis_20261219_213709/all_roi_val_swaps.jpg` · `roi_experiment/error_analysis_20261219_213709/paired_roi_val_factors.csv` · `roi_experiment/error_analysis_20261219_213709/all_roi_val_factors.csv`.

### Validation evidence for the next decision

- Paired: 172/260 correct, macro F1 63.37%. Asphalt → pothole 21, reverse 16 (37/88 errors). All-object: 411/620 correct, macro F1 65.84%. Corresponding swaps 47 and 52 (99/209 errors). On the **same 260 paired crops**, the all-object model got 168 correct with 49 swaps; both missed 64. This is a more useful comparison than unmatched test percentages.
- Paired epoch 5 train/val accuracy 77.36/66.15%; epoch 10 reached 86.03/68.85% and macro F1 68.22%, but val loss rose to 0.9033. Accuracy and loss diverged; do not retroactively switch checkpoints. All-object epoch 7 train/val 81.30/66.29%; epoch 12 reached 85.45/65.32%, val loss 0.8352 and F1 65.35%. Widening gaps argue against simply training longer.
- At ≥90% confidence, 2/39 paired and 11/162 all-object validation predictions were wrong. Review annotation 1233 (asphalt, ~0.55 × 3.27 px, predicted crack at 98.45%), 5828 (pothole → water-filled, both >98%) and 4305 (edge pothole → crack, 97.23%). These are review candidates, not proof of bad labels. There were 19 training and 4 validation boxes with a side below 5 px.
- Small = box area <1% of source. Heavy = estimated geometric letterbox area ≥50%, **not** dark road pixels. All-object validation asphalt errors: 14/25 small vs 64/171 other. Pothole errors: 21/30 heavily padded vs 52/104 other. Effects vary by class and protocol; these associations do not establish causality.
- Of 180 elongated candidates, 142 were cracks. Retain narrow cracks; inspect IDs 2383, 5802 and 5733 for annotation quality. No automatic removals or relabeling. Open-manhole validation recall was 2/6 paired and 8/14 all-object, with 1/254 and 4/606 false positives among negatives. Small denominators make estimates volatile.

### Held-out test description only

Rows = truth, columns = prediction in model ID order 0–4. Paired 150/254 correct; all-object 378/618. Asphalt/pothole swaps accounted for 49/104 and 81/240 errors. Among predictions at ≥90% confidence, 6/55 and 13/142 were incorrect respectively.

```text
Truth              Paired ROI           All-object ROI
Cracks             22  5  0  2  1       125  34  0 18  5
Damaged_Asphalt    13 54  0 21 10        30 105  0 34 19
Open_Manhole        0  0  8  2  0         0   2  8  1  1
Potholes            6 28  1 24  7        17  47  1 68 11
Water_Filled        0  7  0  1 42         5  13  0  2 72
```

See `roi_experiment/error_analysis_20261219_213709/paired_roi_test_class_metrics.csv` and `roi_experiment/error_analysis_20261219_213709/all_roi_test_class_metrics.csv` for precision, recall, F1, support and error shares. Recall is accuracy among actual class members; one-vs-rest accuracy includes true negatives.

## Script inventory

| Scripts | Role |
|---|---|
| [densenet121.py](densenet121.py), [densenet121_finetune.py](densenet121_finetune.py) | Historical full-image pipeline, prediction and fine-tuning. |
| [roi_prepare.py](roi_prepare.py), [roi_train.py](roi_train.py), [EXPERIMENT.md](roi_experiment/EXPERIMENT.md) | Earlier ROI prototypes and design notes; superseded for production of the reported results. |
| [preprocess.py](roi_experiment/preprocess.py), [data.py](roi_experiment/data.py), [model.py](roi_experiment/model.py) | Scene grouping/crops, TensorFlow input and model definition. |
| [review_geometry.py](roi_experiment/review_geometry.py), [final_preprocessing_audit.py](roi_experiment/final_preprocessing_audit.py), [build_review_index.py](roi_experiment/build_review_index.py), [create_review_contact_sheets.py](roi_experiment/create_review_contact_sheets.py) | Geometry checks, audit, derived manifests, visual review. |
| [train.py](roi_experiment/train.py), [evaluate.py](roi_experiment/evaluate.py), [confusion_matrix.py](roi_experiment/confusion_matrix.py), [predict.py](roi_experiment/predict.py) | Initial modular workflow; prediction requires a supplied ROI and explicit model. |
| [quality_train.py](roi_experiment/quality_train.py), [quality_evaluate.py](roi_experiment/quality_evaluate.py) | Audited-manifest workflow; not the final batch runner. |
| [run_approved_experiments.py](roi_experiment/run_approved_experiments.py), [run_cached_experiments.py](roi_experiment/run_cached_experiments.py) | Shared input/evaluation logic and completed frozen runs. |
| [finetune.py](roi_experiment/finetune.py), [resume_finetune.py](roi_experiment/resume_finetune.py), [compare_finetuned.py](roi_experiment/compare_finetuned.py) | Two-rate training, recovery and final reporting. The comparison now reads the completed resumed report without replacing it and supports the historical staging layout. |
| [error_analysis.py](roi_experiment/error_analysis.py) | Inference-only audit; writes new timestamped CSVs and galleries. The existing HTML review is a separate summary. No need to rerun. |

## Proposed Adaptive ROI plan — not executed

**Question:** Can real road context replace large black margins while preserving small damage detail and reducing asphalt/pothole swaps? Test preprocessing before changing architecture or extending training.

1. **Freeze identities.** In a new script, e.g. `roi_experiment/adaptive_preprocess.py`, load the three quality manifests. Join original COCO annotations by annotation_id and image_id; verify filename, category mapping and bbox. Keep all rows and scene assignments. Never recrop a resized PNG. Use a new output root such as `roi_experiment/adaptive_roi_v1/` only if absent.
2. **Define a label-blind crop rule.** Use the existing 20%-per-side crop as control. Candidate: center a square with side max(1.4 × longer box side, minimum context side). Choose candidate minimum sizes from training geometry only; no numeric minimum has been approved. Shift the window inward at borders before clipping, retain the entire visible box and use actual neighboring pixels. If a square cannot fit, preserve the box and aspect ratio and record residual padding. Log requested and actual bounds, shifts, scale, visible target fraction and padding. Do not let tiny targets disappear in oversized windows.
3. **Audit failure cases.** Overlay target polygon, bbox, other annotations and proposed window on sources. Show old/new crops side by side for each class, small boxes, long cracks, edge cases and mixed scenes. Quantify other-object overlap and target size after resizing. Flag questionable geometry or labels for human review; do not alter the source or silently drop samples.
4. **Validate before training.** Write derived manifests, config, counts by class/split, audit JSON and preview index separately. Reuse the same annotation's adaptive crop for both protocols. Assert identical ID sets, labels, splits and counts; confirm duplicate exclusion, no scene/hash leakage, readable 224 × 224 RGB outputs and reproducible bounds. Compare train/validation padding, target coverage and review flags by class. Test checks are structural only. **Stop here for approval.**
5. **After separate approval:** compare fixed vs adaptive using the same training rows, seeds, initialization strategy, normalization, weights, budget and validation-loss checkpoint rule. Train matching frozen heads before matching partial fine-tunes; do not give only one arm a previously adapted checkpoint. Never reuse frozen features across crop policies or during fine-tuning. Track macro F1, class recalls, swap counts, manhole false positives, loss gaps and high-confidence errors. Compare matched predictions and bootstrap by scene, not individual correlated crops. Report paired and all-object results separately.
6. **Decision sequence:** if context helps validation without erasing narrow targets, lock the recipe. If not, inspect annotation ambiguity and target scale before adding capacity. Consider regularization or lower learning rates, then a separate architecture comparison with the same protocol. Predeclare any change to checkpoint criteria. For a new independent generalization claim, collect unseen capture sessions.

**Deployment boundary:** ROI scores assume supplied ground-truth boxes. RetinaNet detects and labels boxes independently. The two models have not been evaluated as a cascade. The classifier has no normal-road class. Evaluate missed damage, spurious detections on normal roads, localization and class-specific AP on independent scenes.
