# LensRoad — road damage classification and detection

LensRoad has two assigned tasks. **DenseNet121** assigns one class to a full image or supplied region. **RetinaNet** finds damage in a full image and returns labeled bounding boxes with scores. They run independently; detector boxes are not automatically passed to DenseNet121.

| Task | Entry point | Local weights | Environment |
|---|---|---|---|
| Image classification | [densenet121.py](densenet121.py) | `results/densenet121_best.keras` or `results_finetuned/densenet121_best.keras` | TensorFlow |
| Crop classification | [ROI predictor](roi_experiment/predict.py) | `roi_experiment/resumed_roi_v1/final/all_roi/best.keras` | TensorFlow |
| Object detection | [RetinaNet predictor](RetinaNet/predict.py) | `RetinaNet/best (1).pth` | CPU PyTorch |

The weights, local dataset and generated outputs are not distributed through Git. Keep the COCO export: it supplies images, categories and bounding boxes. The archive name describes the annotation format, not an additional assigned model.

## Run RetinaNet on Windows

From the repository root in PowerShell, set up the detector once on a fresh checkout. Skip installation if the dedicated environment already exists. Obtain the compatible checkpoint separately and place it at the path above.

```powershell
py -3.12 -m venv .venv-retinanet
$det = '.\.venv-retinanet\Scripts\python.exe'
& $det -m pip install -r .\RetinaNet\requirements.txt
& $det -m pip check
```

Run with a full road photograph. Omit the image argument to open the Windows file picker. Paths supplied on the command line are relative to the terminal; the default weights and results resolve relative to the detector script.

```powershell
$det = '.\.venv-retinanet\Scripts\python.exe'
& $det -B .\RetinaNet\predict.py
# Or supply an image directly:
& $det -B .\RetinaNet\predict.py 'C:\path\to\road.jpg' --conf 0.25
```

The predictor loads the supplied epoch-12 RetinaNet ResNet-50 FPN v2 checkpoint strictly, with background ID 0 and damage IDs 1–5. Each run creates a separate timestamped directory under `RetinaNet/results/` with an annotated JPEG and JSON (label, confidence, pixel coordinates x1/y1/x2/y2). A missing detection does not establish a healthy road.

## RetinaNet box detection — Kaggle

[History](RetinaNet/history.json) contains 15 epochs. Epoch 12 maximizes validation box mAP50–95 and matches the checkpoint. The [test export](RetinaNet/test.json) is an aggregate report, not per-image predictions.

| Split | Box mAP50 | Box mAP50–95 | Micro precision | Micro recall |
|---|---:|---:|---:|---:|
| Validation, epoch 12 | 27.00% | 15.15% | 25.15% | 33.06% |
| Test, Kaggle export | **28.19%** | **16.53%** | **21.48%** | **29.61%** |

COCO box AP uses score-ranked detections (model score floor 0.001, up to 100 per image). Micro precision and recall instead use confidence ≥0.25 and class-aware matching at IoU ≥0.50. Kaggle reported 75.64 ms/image excluding loading, host transfer and the first five images; this is not local CPU latency. Test results are descriptive, not a basis for tuning. These metrics are not classification accuracy.

### Reconstructed detector test split

The archived split matches the deduplicated scene-aware manifests: 316 test images, 96 scene groups, 618 boxes. Replaying the saved weights reproduced Kaggle precision and recall exactly and both mAPs within 0.000004 percentage points. The exports have no remote dataset hash, so this is a numerical reproduction rather than independent proof of file identity.

| Local test class | Objects | AP50 | AP50–95 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Cracks | 182 | 3.00% | 1.02% | 10.26% | 13.19% |
| Damaged asphalt | 188 | 17.76% | 7.34% | 21.30% | 31.38% |
| Open manhole | 12 | 45.91% | 35.59% | 17.14% | 50.00% |
| Potholes | 144 | 20.71% | 10.02% | 28.57% | 26.39% |
| Water-filled potholes | 92 | 53.55% | 28.67% | 32.37% | 60.87% |

183 matched, 669 false-positive detections and 435 missed objects. Of the false positives, 306 partially overlapped a label, 251 had IoU below 0.10 with every label, 103 overlapped a different class at IoU ≥0.50 and 9 were duplicates. Only 12 manholes were annotated; interpret that class cautiously. See [project status](PROJECT_STATUS.md) for reproduction commands and local report paths.

## Integration — one JSON response

[lensroad_predict.py](lensroad_predict.py) runs the full-image fine-tuned DenseNet121 and/or RetinaNet in separate Python processes. No file picker, image upload or output files. Install both environments for `both`. A caller may also use `classification` or `detection` independently.

```powershell
# From the project root. Use the TensorFlow interpreter you installed.
$env:LENSROAD_DENSE_PYTHON = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
$env:LENSROAD_RETINA_PYTHON = (Resolve-Path '.\.venv-retinanet\Scripts\python.exe').Path
py -3.12 -B .\lensroad_predict.py 'C:\path\to\road.jpg' --task both --conf 0.25
```

```python
from lensroad_predict import predict
result = predict("road.jpg", task="both", conf=0.25)
print(result["classification"]["scores"])  # Five full-image probabilities
for box in result["detection"]["detections"]:
    print(box["label"], box["confidence"], box["xyxy"])
```

The response includes schema_version 1, image filename, width and height after EXIF orientation. Box coordinates are absolute pixels in that frame. An empty detections list is valid. The classification branch always chooses one of five damage classes; it cannot confirm a healthy road. Do not combine the two score types. CLI errors go to stderr with a nonzero exit code. For repeated requests, call `predict_local(image, task, conf)` in a persistent worker for **one** task in its own environment; it caches weights. The subprocess convenience wrapper prioritizes isolation over latency.

## DenseNet121 classification study

LensRoad studies whether showing DenseNet121 an annotated road defect instead of the entire scene improves five-class classification. On the same 254 held-out images, the frozen model classified **53.15%** correctly from a crop and **46.85%** from the full scene. Fine-tuning the crop model raised accuracy to **59.06%**.

The ROI models receive a ground-truth bounding box or a manually supplied crop. Their performance assumes the region is already located.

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

## Recorded DenseNet121 results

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

## DenseNet121 installation and use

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

For full-image inference only, use the prediction flag. **Running the baseline script without flags starts training.**

```powershell
& $py -B .\densenet121.py --predict 'C:\path\to\road.jpg' --output .\results_finetuned
```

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

## Limitations and potential follow-up

On validation image 990, RetinaNet found the annotated pothole (95.3% confidence, box IoU 0.851) but also predicted an overlapping open manhole (67.8%) absent from the annotations. This is an inference check, not a detector benchmark. The dataset has no verified damage-free scenes, so it cannot establish the false-alarm rate on healthy roads.

Damaged asphalt and potholes accounted for 37 of 88 paired validation errors and 99 of 209 all-object validation errors through direct swaps. Tiny boxes and extensive padding were associated with errors in some classes, but their causal effect is unknown. Only six paired validation images contain an open manhole. More training increased the train–validation gap.

**Adaptive ROI is planned, not completed.** Compare the fixed crop against a boundary-aware square window that uses real road context instead of black margins. Audit small targets, long cracks and neighboring objects before training. Keep scene IDs and samples fixed, compare on validation and reserve independent scenes for future generalization checks. Deployment would also require localization and evaluation of missed detections and false positives on normal roads.
