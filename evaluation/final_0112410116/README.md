# LensRoad | DenseNet121 and RetinaNet
Student ID 0112410116

## What each model predicts

RetinaNet locates damage in a road photograph. DenseNet121 classifies an annotated crop. Both use five labels (cracks, damaged asphalt, open manholes, potholes and water-filled potholes). DenseNet121 receives a known region and therefore cannot measure full-image localization. Report the two tasks separately.

## Data and selection

The project uses the Multi-class Road-Surface Condition Dataset v13 COCO segmentation export and the corresponding LensRoad YOLO segmentation export. After deduplication, the split contains 2,521 training, 316 validation and 316 test images, with 5,065, 620 and 618 objects respectively. The final experiments use the existing split. The test set was evaluated in earlier experiments as well, so these comparisons are descriptive.

- DenseNet121 uses fixed 224 × 224 grayscale crops converted to RGB. After the initial frozen and tuned stages, the final dense block was fine-tuned with Adam at 0.000005 and frozen batch normalization. The lowest validation loss selected additional epoch 7 (0.7886), with 66.94% validation accuracy.
- RetinaNet uses a ResNet50-FPN v2 backbone. Starting from epoch 12, the classification and regression heads were fine-tuned with AdamW at 0.00001. Validation mAP50–95 selected additional epoch 5 (17.27%). The short side was 640 pixels.

## Test results

| Classifier | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Fixed ROI baseline | 60.52% | 65.98% | 65.99% | 65.82% |
| DenseNet121 E7 | 62.14% | 67.16% | 67.55% | 67.09% |

The new model classified 384 of 618 crops correctly, up from 374. It confused damaged asphalt with potholes 42 times and made the reverse error 38 times. Only 12 test crops contained open manholes.

![DenseNet121 confusion matrix](DenseNet_E7_Confusion.png)

| Detector | Micro precision | Micro recall | Micro F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Original E12 | 21.48% | 29.61% | 24.90% | 183 | 669 | 435 |
| Head640 | 21.64% | 33.66% | 26.35% | 208 | 753 | 410 |

Head640 obtained 29.67% mAP50 and 17.65% mAP50–95 using 101-point interpolated AP. Precision, recall and F1 use one-to-one class matches at score ≥ 0.25 and IoU ≥ 0.50. The detector found 25 more objects but produced 84 more false positives. Crack detections fell from 24 to 21 of 182. A wrong-class match is both a miss and a false positive. An image counts as fully correct only if every annotation matches and no extra prediction remains (30 of 316).

![RetinaNet detection matrix](Head640_Confusion.png)

## Run from the repository root

Use the project's prepared data and trained checkpoints. This folder contains metrics and notebooks only. The local scripts verify the specific model files used in this evaluation. A retrained checkpoint may have a different hash.

1. Use Python 3.12 with TensorFlow, Pillow and NumPy for the classifier. Create a separate .venv-retinanet environment with PyTorch, torchvision, NumPy and Pillow for detection.
2. Keep DenseNet_Continue.zip and LensRoad_Head640.zip at the repository root. Keep the extracted COCO dataset under results/_dataset, the quality_v1 manifests and prepared_v2 crops under roi_experiment. Head640_Test.py also reads the test manifest and annotations in LensRoad_V2_test_fvtlf3ad.zip from the project or parent directory. It discards the old predictions and runs the new weights.
3. Run these PowerShell commands one at a time.

```powershell
py -3.12 lensroad_live.py 449
py -3.12 test_densenet_e7.py
.\.venv-retinanet\Scripts\python.exe Head640_Test.py
```

The first command runs independent predictions for a selected example. Use --list for other test IDs. The two evaluation commands produce new reports outside the repository.

## Training inputs

Use prepare_lensroad_fixed.py and LensRoad_DenseNet_ROI.ipynb for the initial crop experiment. The continuation notebook needs LensRoad_ROI_V2 and DenseNet_ROI_Results.zip. The detector notebook needs the LensRoad YOLO Segmentation Dataset and original epoch 12 checkpoint. See each notebook for the exact input checks. Model archives, datasets and private paths are excluded from this folder.
