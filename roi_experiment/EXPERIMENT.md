# ROI experiment and review guide

> Historical prototype. See the [README](../README.md) and [project status](../PROJECT_STATUS.md) for the final paired and all-object protocols.

No training is authorized by preprocessing. Review `prepared_v2/summary.json`, `crop_previews.jpg`, `review_candidates.csv`, and `near_duplicate_pairs.csv` before deciding whether to train. The source COCO export is already stretched, grayscale and augmented; letterboxing preserves the exported crop's aspect ratio but cannot restore original color or proportions.

Run from the project root in the VS Code PowerShell terminal after creating the virtual environment described in the README:

```powershell
& '.\.venv\Scripts\python.exe' -B roi_experiment\train.py --mode roi
& '.\.venv\Scripts\python.exe' -B roi_experiment\train.py --mode full
```

These commands only check the manifests. After explicit approval, add `--start-training` to run each mode. The ImageNet weights may need a download. Each training output directory is created exclusively so reruns cannot silently replace results. After training, evaluate validation first:

```powershell
& '.\.venv\Scripts\python.exe' -B roi_experiment\evaluate.py --mode roi --split val
& '.\.venv\Scripts\python.exe' -B roi_experiment\confusion_matrix.py roi_experiment\training_roi\evaluation_val\object_confusion.csv roi_experiment\training_roi\evaluation_val\object_confusion.png
```

Run corresponding commands for `--mode full`. Evaluate `--split test` only after choices are fixed. Evaluation output directories and plot paths must not already exist. `predict.py IMAGE --model MODEL` classifies an already localized, context-padded crop; it does not locate damage.

## Comparison protocol

Both proposed modes use the same scene split, training object rows, class weights, ImageNet initialization, optimization and selection rule. The ROI mode sees one ground-truth bounding box plus 20% context on each side; the full-image control sees the complete image for each object row. This deliberately exposes the full-image control to conflicting target labels when multiple classes occur in one image; it is an object-label control, not a conventional multilabel image classifier. Repeated images and augmented variants also weight scenes unevenly. A separate multilabel full-image baseline and a scene-balanced analysis would be needed for a broader comparison.

Object reports evaluate individual annotation labels on all usable objects. They are oracle-box classification results, not detector performance. Image reports compare only single-label images, aggregating object probabilities by mean; ROI aggregation assumes the annotated object boxes are known. Multiclass images are excluded from that image-level accuracy. Counts are correlated by scene and augmented variant; compare per-scene outcomes and uncertainty as well. The historical 53.44% is on a different split and image-level task, and cannot establish an apples-to-apples improvement.

## Localization at inference

Ground-truth COCO boxes are not available for a new road photograph. A separately trained and validated detector or segmentation model must first propose damage boxes, or a human must supply boxes. Apply the same 20% context padding, clipping, grayscale conversion and aspect-preserving resize to each proposed crop before using `predict.py`. A detector may miss objects, produce false positives or overlapping boxes, and the classifier has no normal-road class; neither softmax confidence nor an oracle-box score measures these errors. For deployment, evaluate detector recall/precision and end-to-end class-aware detection on independently labeled, scene-held-out real photographs, including normal roads. No detector is included or trained here.

## Split limitations

Groups combine source names, byte-identical images, perceptual hashes at Hamming distance at most four and timestamped frames at most 30 seconds apart, transitively. This catches identifiable neighbors but cannot prove that untimestamped or visually altered images are independent. A session/camera/location manifest and human review are needed before claiming leakage-free evaluation. The output lists matching perceptual pairs and candidate annotations; class labels are not automatically corrected. Avoid reusing the historical trained checkpoint because its training split overlaps this experiment's new test split.
