# LensRoad | RetinaNet false-positive audit

20 December 2026 · Epoch 12 · ResNet-50 FPN v2 · Inference only

**Decision: do not use this checkpoint for unattended road inspection.** It reproduces the Kaggle metrics, but it assigns high scores to road background and confuses different defects. There is no evidence that swapping class IDs, rescaling the output coordinates or tightening NMS would fix the reported incident. The first investment should be verified negative examples, more independent manhole scenes and consistent labels, not more epochs on this export.

## 1. Village road: reproduced, not a drawing error

The only original in [test_images](../test_images/) was a 675 × 900 color WebP. Using [predict.py](predict.py) and [the original checkpoint](best%20%281%29.pth) at 0.25, both results agree with the earlier prediction files. This is a user-reported normal road, not a labeled validation or test sample. The manhole box spans the foreground road and the crack box lands on a tree. Neither is visually supported.

| Output | Score | Original pixel coordinates (left, top, right, bottom) | Frame area |
|---|---:|---|---:|
| Open_Manhole | 80.51% | 77.42, 355.88, 665.09, 876.74 | 50.39% |
| Cracks | 33.45% | 459.55, 343.19, 484.14, 406.38 | 0.26% |

![Both original predictions, unchanged](results/audit_v2/external_0.png)

**Where the giant box came from.** The [anchor trace](results/audit_v2/anchor_trace.json) inspects all 103,635 anchors. The winning P6 anchor was 406 × 406 at resized coordinates (117,407)–(523,813). Learned regression expanded it to (73.41,337.29)–(630.60,830.95) before display. Scaling by 675/640 and 900/853 reproduces the returned box within 0.01 px. The crack came from a narrow P3 anchor. At the original threshold, all 28 manhole candidates overlap the winning manhole by IoU >0.50, and both crack candidates overlap the winning crack. NMS correctly retained one of each. These are correlated anchors, not 28 independent votes. A score is not a calibrated probability of actual damage. Frame area is not road area.

**Sensitivity check, not a proposed fix.** [Separate input probes](results/audit_v2/external_0.json) gave a water-filled pothole at 64.45% after grayscale conversion, a manhole at 55.27% after square stretching, and two water-filled potholes at 64.07% and 54.99% after both. Appearance and shape matter, but matching the training export did not produce a clean negative. One image cannot isolate color, perspective, textures or shadows as the cause.

## 2. What was verified

- Compared the local Kaggle training notebook (LensRoad_RetinaNet.ipynb in Downloads), checkpoint metadata, installed Torchvision source, [replay](replay.py), [scorer](score_replay.py) and predictor. Strict state loading succeeded in eval mode. [Runtime configuration and SHA-256](results/audit_v2/model.json): torch 2.8.0+cpu, torchvision 0.23.0+cpu. The archived polygon package is a data source, not a different detector.
- All 3,153 archive JPEGs match the original COCO export byte-for-byte and by manifest hash. Image, scene, split, class and annotation keys match the deduplicated ROI manifests. All 6,303 polygon records match source vertices after removing repeated closure; all coordinates in bounds, positive box dimensions, maximum discrepancy from stored COCO xywh about 0.005 px. This verifies conversion, **not** human label correctness.
- The notebook takes normalized polygon x/y minima and maxima, scales by image width and height and uses absolute xyxy targets. The evaluator converts xyxy to xywh for COCO. Predictor uses EXIF orientation, PIL RGB, float [0,1] tensors; no BGR swap or second normalization. Internal means (0.485,0.456,0.406), SDs (0.229,0.224,0.225), bilinear short side 640, long side capped at 1024. The example became 640 × 853, then batch-padded to 640 × 864. Returned boxes use the unpadded image. The external aspect ratio is preserved; training images were already square.
- The six-channel GroupNorm classification head uses independent sigmoid scores. Archive ID + 1 is the training target and source COCO category. Channel 0 is reserved, never a positive class; background anchors have all-zero focal targets, not a background softmax label. The predictor only emits channels 1–5 and indexes the class list at ID minus one. Maximum channel-0 score on the external image was 0.00083. No off-by-one error found.

| Archive → network | Class | Train objects | Validation | Test | Train scenes | Median train box, % frame |
|---|---|---:|---:|---:|---:|---:|
| 0 → 1 | Cracks | 1,418 | 140 | 182 | 150 | 1.08 |
| 1 → 2 | Damaged_Asphalt | 1,454 | 196 | 188 | 323 | 7.51 |
| 2 → 3 | Open_Manhole | 100 | 14 | 12 | 20 | 27.48 |
| 3 → 4 | Potholes | 1,047 | 134 | 144 | 297 | 3.63 |
| 4 → 5 | Water_Filled_Potholes | 1,046 | 136 | 92 | 154 | 6.73 |
| | Objects | 5,065 | 620 | 618 | | |
| | Images | 2,521 | 316 | 316 | | |
| | Scene groups | 631 | 77 | 96 | | |

## 3. Data quality and representativeness

**Confirmed distribution gap.** Every decoded image is a 640 × 640 grayscale image (equal RGB channels). Export metadata describes square stretching, flips including vertical flips, brightness and exposure variation. There are **zero empty-label images**. The model sees background anchors within positive frames, but there is no explicit healthy-road or non-road cohort to measure false alarms on clean images. This is a material gap for full-color village photographs.

**Manholes.** Only 1.97% of train objects; asphalt outnumbers them 14.54:1. Scene 30 supplies 54 of 100, scene 169 another 10. **All 55 training manholes occupying at least 25% of the frame come from those two groups** (45 + 10). Six cover at least half. The median drops from 27.48% to 2.71% on validation and 4.35% on test. The largest validation manhole covers 23.54%. Large close-ups can be legitimate (image 859), not bad coordinates. A learned association between large foreground regions and manholes is plausible, not proven.

At 0.25, **all 11 validation manhole predictions covering ≥25% of the frame were false positives**: six wrong-class, four low overlap, one partial. Image 1409 has a 93.12% manhole covering 53.71% against a water-filled pothole. Across all sizes, 17 of 28 manhole FPs were class confusions: 9 potholes, 7 water-filled potholes, 1 asphalt. Eight true positives came from only three scenes. Do not impose a size cutoff: this validation set has no giant manhole targets and cannot measure the cost.

**Box and polygon review.** [All annotation IDs and geometry](results/audit_v2/geometry.csv) · [Summary by class and split](results/audit_v2/geometry_summary.csv). Counts overlap; box area is width × height divided by frame area.

| Flag | Train | All |
|---|---:|---:|
| Box ≥25% / ≥50% / ≥75% | 782 / 271 / 47 | 974 / 335 / 61 |
| Box <1% | 1,253 | 1,544 |
| Long/short side ≥8 | 136 | 180 |
| Short side <5 px / <1 px | 19 / 6 | 23 / 9 |
| Rasterized polygon fills <10% of box | 100 | 120 |

- **Inconsistent supervision:** training images 86 and 1462 show the same patch (431 interior feature inliers). One labels the patch as asphalt (#180); the other labels only two edge cracks (#2905, #2906). These are credible omissions or differences in annotation policy. They do not prove which label is correct. No automated method here can count all missing objects; independently re-label a blinded scene sample and adjudicate disagreements.
- **Review first:** #2272 and #727 enclose almost the whole blurred scene as cracks, with ~85% polygon fill. #2155 is only 0.105 × 0.056 px; three training boxes are subpixel in both dimensions. These are not useful localized targets at this resolution. Raster fill can exceed 100% for subpixel boxes due to pixel quantization. Inspect source boundaries and clipping before correcting them. Existing crossing flags: #831, #3154, #3493, #5091. Crossing does not necessarily spoil the enclosing box.
- **Crack geometry:** all 120 sparse boxes are cracks. #5140 encloses 30.39% of the frame but the crack fills just 2.35% of that rectangle. #4162 is 44.7:1. A real diagonal crack can have both a large box and little damage. Do not bulk-delete narrow annotations.
- With the configured anchor sizes and ratios (0.5, 1, 2), even optimally centered unregressed anchors cannot reach IoU 0.50 for 468/1,418 training cracks (33.0%), versus 85 asphalt, 66 water-filled, 46 potholes and zero manholes. This is a geometric diagnostic, not a missed-object count: low-quality matching and box regression can still learn. Validation COCO AP50–95 was ~3.0% small, 8.3% medium, 19.4% large. Thin vertical structures such as tree edges are plausible distractors; no attribution experiment proves the learned cue.

![Training review: gold boxes, turquoise polygons; captions describe largest box](results/audit_v2/training.jpg)

### Duplicate and leakage checks

The earlier exact duplicate (3136, retained counterpart 1821) is absent from the deduplicated set. All 3,153 decoded pixel hashes are distinct. No SHA, source-name group (1,255) or scene group (804) crosses splits. A 63-bit DCT hash found 365 unflipped pairs at distance ≤4, none across splits. Allowing four flip orientations and distance ≤8 gave [1,670 candidate pairs](results/audit_v2/pairs.csv), 23 across splits, zero across at ≤4. All 1,406 candidates with aligned thumbnail correlation ≥0.99 are within split. Pairs are not independent image counts.

[Visual shortlist](results/audit_v2/cross_split.jpg) · [Full-frame registration](results/audit_v2/registration.csv) · [Interior registration](results/audit_v2/interior.csv). SIFT ratio test 0.75, homography RANSAC 4 px, best of four orientations. Some pairs gave up to 53 inliers with borders, but **at most five** after excluding 75 px top/bottom and 50 px each side, versus 431 for the known within-train pair. Repeated map overlays can mimic matches. No convincing cross-split duplicate was confirmed; nearby views with changed perspective or poor texture can evade this screen. Split unchanged.

## 4. Validation-only operating points

[Full sweep, 486 rows](results/audit_v2/sweep.csv) · [Per-detection matches](results/audit_v2/matches.csv) · [Summary](results/audit_v2/validation.json) · [Scene sensitivity](results/audit_v2/sensitivity.csv)

Replayed all 316 validation images with native score floor 0.001 and post-NMS limit 100. COCO box mAP50 **27.00%**, mAP50–95 **15.15%**, both within 0.00001 percentage points of epoch 12. Precision and recall matched exactly. Class-aware score-ordered one-to-one matches at IoU ≥0.50; filter by score ≥ threshold from 0.10 through 0.90 in 0.01 steps. Maximized F1 separately per class, higher threshold on ties. Removing lower scores cannot change earlier matches. Zero predictions count as zero precision. These are exploratory validation estimates, not new test results.

| Class | P / R / F1 at 0.25 (%) | Candidate | P / R / F1 at candidate (%) | TP / FP / FN | Optimum omitting one positive scene |
|---|---|---:|---|---|---|
| Cracks | 6.04 / 7.86 / 6.83 | 0.36 | 12.31 / 5.71 / 7.80 | 8 / 57 / 132 | 0.22–0.36 |
| Damaged_Asphalt | 23.49 / 33.67 / 27.67 | 0.51 | 35.29 / 24.49 / 28.92 | 48 / 88 / 148 | 0.42–0.51 |
| Open_Manhole | 22.22 / 57.14 / 32.00 | 0.51 | 40.00 / 57.14 / 47.06 | 8 / 12 / 6 | 0.51–0.60 |
| Potholes | 30.49 / 37.31 / 33.56 | 0.58 | 57.58 / 28.36 / 38.00 | 38 / 28 / 96 | 0.58–0.72 |
| Water_Filled_Potholes | 46.05 / 51.47 / 48.61 | 0.64 | 79.01 / 47.06 / 58.99 | 64 / 17 / 72 | 0.53–0.64 |

| Global score | TP | FP | FN | Micro precision / recall / F1 (%) |
|---|---:|---:|---:|---|
| 0.10 | 286 | 2,510 | 334 | 10.23 / 46.13 / 16.74 |
| 0.20 | 223 | 850 | 397 | 20.78 / 35.97 / 26.34 |
| 0.25 original | 205 | 610 | 415 | 25.15 / 33.06 / 28.57 |
| 0.30 | 191 | 466 | 429 | 29.07 / 30.81 / 29.91 |
| 0.40 | 177 | 288 | 443 | 38.06 / 28.55 / 32.63 |
| 0.50 | 162 | 187 | 458 | 46.42 / 26.13 / 33.44 |
| 0.53 best micro | 160 | 172 | 460 | 48.19 / 25.81 / 33.61 |
| 0.60 | 145 | 124 | 475 | 53.90 / 23.39 / 32.62 |
| 0.70 | 129 | 84 | 491 | 60.56 / 20.81 / 30.97 |
| 0.80 | 103 | 44 | 517 | 70.07 / 16.61 / 26.86 |
| 0.90 | 73 | 27 | 547 | 73.00 / 11.77 / 20.28 |
| Per-class candidates | 166 | 202 | 454 | 45.11 / 26.77 / 33.60 |

**Recommendation:** use the class candidates as review-queue experiments only if precision and recall have equal importance per class. They lose 39 true positives while eliminating 408 false positives versus 0.25. A single 0.53 is nearly identical on micro F1. Neither makes crack detection reliable. The manhole candidate retains the village error; the crack candidate would hide the tree, not correct the model. Only 14 manholes in five validation scenes; the sensitivity ranges are not confidence intervals. No settings were applied.

![Validation curves](results/audit_v2/curves.png)

## 5. Overlap and error patterns

At 0.25 validation FPs comprise 251 partial overlaps (0.10 to below 0.50), 233 low overlaps (<0.10), 126 wrong-class overlaps (≥0.50), and zero same-class duplicates against already matched targets. Of 171 crack FPs, 97 are low, 69 partial and 5 wrong-class. Low overlap can include unannotated defects. **27 FPs scored ≥0.90.**

Torchvision retains up to 1,000 candidates per pyramid level before class-aware NMS at 0.50. [161 surviving pairs](results/audit_v2/overlaps.csv) at IoU ≥0.50 across 114 images were all different-class pairs, including 81 asphalt/pothole. In 86 pairs neither matched, in 75 one matched. These counts are pairs, not unique errors. Class-agnostic suppression could discard a correct lower-scoring label or nearby genuine defects; it cannot solve isolated background hallucinations. Do not silently merge categories.

![Validation errors: red prediction, green annotations; highest errors from distinct scenes per class](results/audit_v2/validation_errors.jpg)

### Original test results — descriptive only

[Original replay and plots](results/audit_v1/REPORT.md) · [Test examples](results/audit_v1/false_positives.jpg) · [Per-class data](results/audit_v1/by_class.csv). No test sweep. At 0.25: **183 TP, 669 FP, 435 FN; precision 21.48%, recall 29.61%, micro F1 24.90%**. COCO mAP50 28.19%, mAP50–95 16.53%. The existing replay agrees with Kaggle to within 0.000004 percentage points. AP integrates a ranked curve; it is not precision at 0.25.

| Class | AP50 | Precision | Recall | F1 | TP / FP / FN |
|---|---:|---:|---:|---:|---|
| Cracks | 3.00% | 10.26% | 13.19% | 11.54% | 24 / 210 / 158 |
| Damaged_Asphalt | 17.76% | 21.30% | 31.38% | 25.38% | 59 / 218 / 129 |
| Open_Manhole | 45.91% | 17.14% | 50.00% | 25.53% | 6 / 29 / 6 |
| Potholes | 20.71% | 28.57% | 26.39% | 27.44% | 38 / 95 / 106 |
| Water_Filled_Potholes | 53.55% | 32.37% | 60.87% | 42.26% | 56 / 117 / 36 |

306 partial, 251 low, 103 wrong-class and 9 duplicate FPs; 37 ≥0.90. Of wrong-class detections, 41 were potholes predicted as asphalt and 23 the reverse. This reinforces the need for a clear labeling policy, not a test-tuned threshold.

## 6. Prioritized next experiment — proposal only

[History](history.json) contains 15 epochs. Epoch 12 maximizes validation mAP50–95. Loss fell from 0.1622 at 12 to 0.1005 at 15, while validation mAP50–95 fell from 15.15% to 12.80% with a temporary rebound. Consistent with overfitting or scene variance, not proof of optimizer failure. The notebook used pretrained RetinaNet v2, replaced classification head, AdamW 1e-4, weight decay 1e-4, batch 2, AMP, gradient clipping at 10, seed 42. No online augmentation evident. Existing preprocessing is internally consistent but unrepresentative of deployment. Evidence favors data coverage and learned localization/class confusion over a predictor bug.

1. **Collect negatives before tuning.** Create a separate, reviewed field benchmark with healthy village and urban roads, shade, trees, drains, intact covers, patches, puddles, lane edges and non-road photos. Start with at least 200 independent healthy scenes for evaluation and additional disjoint training negatives; keep the reported image as a regression example, not training data. Record any-alert rate per healthy image, false boxes/image and per-class high-score false alarms. Use verified empty targets, not a sixth damage class. Do not relabel unreviewed low-overlap predictions as negatives.
2. **Fix supervision in a versioned copy.** Independently review pairs like 86/1462, subpixel fragments, giant boxes and thin cracks. Define when cracks on patches coexist and distinguish missing covers, dry potholes and standing water. Collect more independent manholes at distance and in context, not more flips of scene 30. Restore genuine RGB and native aspect ratio from sources where available; grayscale cannot recover color. Group by route/capture before augmentation and check registration without borders. Preserve the legacy splits and report new field cohorts separately.
3. **Controlled Kaggle T4 runs.** First reproduce the baseline; then change one factor per run: verified empty images (start around 20% of training images), curated labels/diverse scenes, then geometry. Use [T4 hardware](https://www.nvidia.com/en-us/data-center/tesla-t4/) with [PyTorch mixed precision](https://docs.pytorch.org/docs/stable/amp.html), batch 2 at 640/1024, start with the same AdamW and seed. Measure peak memory, use batch 1 with accumulation if needed. Keep focal loss initially; sample scenes rather than repeatedly weighting the same rare images. Avoid vertical flips and heavy transforms. Save optimizer, scaler, scheduler, seed and split hash. Cap at 25 epochs, warm up one epoch, reduce LR on validation plateau, early-stop after five unimproved epochs. Select by validation mAP50–95, monitor per-class AP/recall and negative false alarms.
4. **Crack-specific ablation.** Compare higher real source resolution or overlapping tiles with context against baseline, then test narrower ratios and smaller anchors. Rebuild compatible head dimensions if anchor count changes; log actual positive-anchor coverage and edge truncation. Do not infer gains from upscaling blurred source pixels. Keep standard class-aware NMS as control and measure any alternative against adjacent true objects.
5. **Freeze before evaluation.** Choose alert costs and minimum recall on validation plus a separate healthy calibration cohort. Report scene-level uncertainty across seeds; lock thresholds before evaluating independent field data. Retain original raw outputs for review. No deployment claim from damage-only images.

## Reproducibility and preservation

The [legacy replay](replay.py) resolves the local archived ZIP in the sibling LensRoad_backup_20261220 directory. The new scripts use that archive read-only. [Inference](audit_inference.py) checks checkpoint and archive hashes. [Geometry](audit_data.py) uses the local COCO export and ROI manifests. [Trace](audit_anchors.py), [thresholds](audit_thresholds.py), [examples](audit_examples.py) and [sensitivity](audit_stability.py) produce local artifacts under [audit_v2](results/audit_v2/). Generated files are ignored by Git. These are **fresh-output** commands, not needed to read this completed audit. For another run use a new OUT directory in a copy of the audit scripts; exclusive writes protect existing tables.

~~~powershell
Set-Location D:\263\LensRoad
$det = ".\.venv-retinanet\Scripts\python.exe"
$base = "C:\Users\Fagun\AppData\Local\Programs\Python\Python312\python.exe"
& $det -B RetinaNet\audit_inference.py
& $det -B RetinaNet\audit_anchors.py
& $base -B RetinaNet\audit_data.py
& $det -B RetinaNet\audit_thresholds.py
& $base -B RetinaNet\audit_examples.py
& $base -B RetinaNet\audit_stability.py
~~~

No training, new package installation, change to inference defaults, dataset edits, split changes, checkpoint edits or Git publication.
