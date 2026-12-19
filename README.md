# LensRoad

LensRoad studies whether showing DenseNet121 an annotated road defect instead of the entire scene improves five-class classification. On the same 254 held-out images, the frozen model classified **53.15%** correctly from a crop and **46.85%** from the full scene. Fine-tuning the crop model raised accuracy to **59.06%**.

**Scope:** this is a classification study, not a road damage detector. The ROI models receive a ground-truth bounding box or a manually supplied crop. This repository contains code and documentation, not images, weights or generated reports.

## Dataset and evaluation design

The local export identifies the source as [Fydp_potholes, version 13](https://universe.roboflow.com/fydppotholes/fydp_potholes-9wkcq), distributed via Roboflow under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) according to its dataset metadata. The export contains 3,154 grayscale images stretched to 640 × 640 and 6,304 COCO segmentation annotations. Augmented variants were already present.

The five output classes, in order, are cracks, damaged asphalt, open manhole, potholes and water-filled potholes. The audit excluded one identical training image and its matching object from derived manifests only.

| Protocol | Training | Validation | Test | Unit |
|---|---:|---:|---:|---|
| Historical full image | 2,099 | 264 | 262 | Single-label image, earlier split |
| Paired full image and ROI | 2,111 | 260 | 254 | Same single-label image in both arms |
| All-object ROI | 5,065 | 620 | 618 | One annotated object |

The scene-aware split groups related filenames, neighboring timestamped frames within 30 seconds, identical hashes and perceptual matches within Hamming distance four. The audit found no known group or flagged duplicate crossing splits. The grouping is heuristic, not proof of independence.

The paired experiment uses the largest annotated box per eligible image. The all-object experiment retains all 6,303 deduplicated objects, including 1,820 from 528 multi-class images. Multiple objects and augmented frames from one scene are correlated.

## Method

1. **Crop:** expand each COCO box by 20% on each side, clip to the image and letterbox to 224 × 224 with black padding. Preserve aspect ratio. Polygons support visual review, not masking.
2. **Normalize:** convert to grayscale replicated across three channels and apply DenseNet preprocessing. No additional augmentation or oversampling.
3. **Frozen baseline:** ImageNet DenseNet121 without its original classifier → global average pooling → dropout 0.3 → five-way softmax with L2 regularization (1e-4). Cache fixed features only for frozen runs. Use Adam at 1e-4.
4. **Partial fine-tuning:** start from each best frozen ROI checkpoint. Enable gradients for the last dense block except BatchNormalization. Use uncached images and separate AdamW learning rates of 1e-5 for the backbone and 1e-4 for the classifier. Halve both rates after two validation-loss plateaus.
5. **Selection:** for the scene-aware runs, use seed 42, batch size 16, training-frequency-weighted sparse cross-entropy, up to 30 epochs per stage and early stopping with patience five. Select the lowest validation-loss checkpoint. Test results are descriptive only.

## Recorded results

All values are percentages. Precision, recall and F1 are macro averages on the test split.

| DenseNet121 experiment | Test accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Historical full image, frozen | 51.91 | 59.77 | 56.73 | 57.55 |
| Historical full image, last 40 layers excluding BN | 53.44 | 58.72 | 57.87 | 57.87 |
| Paired full image, frozen | 46.85 | 53.06 | 53.78 | 52.20 |
| Paired ROI, frozen | 53.15 | 58.82 | 64.42 | 60.18 |
| Paired ROI, fine-tuned | **59.06** | 63.60 | 65.76 | 64.04 |
| All-object ROI, frozen | 56.15 | 59.08 | 61.98 | 60.22 |
| All-object ROI, fine-tuned | **61.17** | 66.74 | 63.34 | 64.55 |

Compare rows within a protocol. The 61.17% figure counts objects, not images. It does not establish superiority over the paired model. There is no fine-tuned paired full-image control. The first paired fine-tuning run resumed after epoch four without the original optimizer moments; exact replication is not guaranteed.

## Installation and use

The recorded environment was Windows with CPython 3.12.10. From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py -B -c "import tensorflow as tf; print(tf.__version__)"
& $py -B .\roi_experiment\model.py
```

The last command prints the architecture without loading weights or training. The [requirements](requirements.txt) pin versions from the working environment, not all transitive dependencies.

### Prepare data in a fresh checkout

Obtain the matching v13 COCO segmentation export separately. Place it in the project root as `Multi-class Road-Surface Condition Dataset.v13i.coco-segmentation.zip`. The exact archive name matters because the ROI scripts expect the extracted folder under `results/_dataset/<archive stem>/train/` with images and `_annotations.coco.json`.

Run these **only in a fresh workspace**. They write local datasets, manifests and review outputs, not trained models. Stop if any step fails; do not overwrite an existing experiment.

```powershell
& $py -B .\densenet121.py --data-only
& $py -B .\roi_experiment\preprocess.py
& $py -B .\roi_experiment\review_geometry.py
& $py -B .\roi_experiment\final_preprocessing_audit.py
& $py -B .\roi_experiment\quality_train.py --experiment paired_roi
```

The last command is a dry check. Confirm zero issues in `roi_experiment/quality_v1/report.json` and compare counts above. The validated manifests reside in `quality_v1/`; their crop paths resolve relative to `prepared_v2/`. ImageNet initialization may require a download when training.

### Predict a supplied crop

With a compatible local five-class checkpoint and an already localized damage crop, replace both example paths:

```powershell
& $py -B .\roi_experiment\predict.py 'C:\path\to\crop.png' --model 'C:\path\to\best.keras'
```

There is no normal-road class. A high score does not establish that damage is present.

## Code guide

- [Baseline](densenet121.py) and [historical fine-tuning](densenet121_finetune.py)
- [Scene grouping and crops](roi_experiment/preprocess.py), [quality audit](roi_experiment/final_preprocessing_audit.py), [input pipeline](roi_experiment/data.py) and [architecture](roi_experiment/model.py)
- [Frozen experiments](roi_experiment/run_cached_experiments.py), [partial fine-tuning](roi_experiment/finetune.py) and [run-specific recovery](roi_experiment/resume_finetune.py). Recovery requires prior local state; it is not a fresh training entry point.
- [Error analysis](roi_experiment/error_analysis.py) and [project handoff](PROJECT_STATUS.md) with checkpoint paths, confusion matrices, script inventory and future work

## Limitations and next experiment

Damaged asphalt and potholes accounted for 37 of 88 paired validation errors and 99 of 209 all-object validation errors through direct swaps. Tiny boxes and extensive padding were associated with errors in some classes, but their causal effect is unknown. Only six paired validation images contain an open manhole. More training increased the train–validation gap.

**Adaptive ROI is planned, not completed.** Compare the fixed crop against a boundary-aware square window that uses real road context instead of black margins. Audit small targets, long cracks and neighboring objects before training. Keep scene IDs and samples fixed, compare on validation and reserve independent scenes for future generalization checks. Deployment would also require localization and evaluation of missed detections and false positives on normal roads.
