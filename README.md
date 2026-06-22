# Hybrid Wildlife Detection

A single-model wildlife detector that integrates techniques from three 2024 research papers into one PyTorch architecture, tuned to fit a **6 GB RTX 3060** and trained on the Missouri Camera Traps dataset (21 classes, COCO format).

> Author: **Sameer Asif** ([github.com/sameerasif189](https://github.com/sameerasif189))
> Course project, FAST-NUCES Islamabad — BS Artificial Intelligence.

## Research papers integrated

1. **PyTorch-Wildlife** (Beery et al., 2024) — conservation-focused multi-scale features and attention.
2. **YOLOv8 Camera Trap** (Subedi et al., 2024) — generalisation-oriented augmentation and multi-task heads.
3. **AI Wildlife Management** (Mustafić et al., 2024) — feature fusion across multiple scales.

## Architecture summary

```
Image (640x640, 3ch)
        │
        ▼
EfficientNet-B0 backbone (timm, pretrained ImageNet)
        │
        ▼   features at stages 2, 3, 4   (channels: 40, 112, 1280)
Bilinear upsample-to-common-size
        │
        ▼
Concat + 1x1 Conv -> 256 ch  (multi-scale fusion, Mustafić et al.)
        │
        ▼
Spatial-attention map (3x3 conv -> 1x1 conv -> sigmoid)  (Beery et al.)
        │
        ▼  attended_features = fused * attention_map
        ├──────────────────────────────────────────────────────────┐
        ▼                                                          ▼
Detection head (2x 3x3 conv blocks, 256 -> 128 -> 64)      Classification head
        │                                                          │
        ├──────► BBox head (3x3 -> 1x1, 4 channels)                 │
        ├──────► Objectness head (3x3 -> 1x1 -> sigmoid)            │
        ▼                                                          ▼
                                                  GAP -> Linear(256, 128) -> Dropout -> Linear(128, 21 classes)
```

Total: **~4.5 M parameters**.

## Training setup

| Component        | Value                                                      |
|------------------|------------------------------------------------------------|
| Backbone         | `timm.create_model('efficientnet_b0', pretrained=True, features_only=True, out_indices=(2, 3, 4))` |
| Image size       | 640 px (single-stage demo also runs at 320 px)             |
| Batch size       | 6 (gradient accumulation x2 = effective 12) on 6 GB VRAM   |
| Optimiser        | AdamW                                                      |
| LR schedule      | OneCycle / CosineAnnealing                                 |
| Loss             | Hybrid: cross-entropy (cls) + smooth-L1 (bbox) + BCE (obj) |
| Split            | Stratified 70 / 15 / 15 (train / val / test)               |
| Augmentation     | `albumentations` — color, blur, weather (fog/rain/shadow), geometric, CoarseDropout |
| Early stopping   | Triggered if val loss exceeds best of last 3 epochs        |
| Hardware target  | NVIDIA RTX 3060 6 GB                                       |

## Dataset

[Missouri Camera Traps Set 1](https://lila.science/datasets/missouri-camera-traps/) (COCO format) — 21 wildlife species (deer, squirrel, raccoon, etc.).

The dataset and metadata zip files are not included in this repo (too large). Place them at:

```
Downloads/missouri_camera_traps_images.zip
Downloads/missouri_camera_traps_set1_1.21.json.zip
```

The notebook handles extraction and pre-processing on first run.

## Evaluation

After training, `ComprehensiveTester.evaluate_model()` produces:

- Per-class precision / recall / F1 score
- Confusion matrix (`confusion_matrix_detailed.png`)
- Precision-recall curves (`precision_recall_curves.png`)
- Class-wise accuracy bar chart (`class_wise_accuracy.png`)
- Sample predictions with confidence overlays (`sample_predictions_with_confidence.png`)
- Loss + accuracy curves and a summary text panel (`comprehensive_training_testing_results.png`)
- Top-5 best-performing classes by F1

## Run

```bash
pip install -r requirements.txt
jupyter notebook hybrid_wildlife_detection.ipynb
```

The notebook is self-contained: it sets up GPU, defines the `HybridWildlifeModel`, the `WildlifeAugmentation` pipeline, the `HybridWildlifeLoss`, the `StratifiedWildlifeDataset`, and the `StratifiedTrainingPipeline`, then runs `run_stratified_pipeline()` end-to-end.

## Stack

PyTorch · timm · albumentations · OpenCV · NumPy · pandas · scikit-learn · matplotlib · seaborn · PyYAML · tqdm
