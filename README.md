# 🧠 Brain Tumor Segmentation using U-Net

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

Semantic segmentation of brain tumors in MRI images using a **U-Net with ResNet34 encoder** (ImageNet pretrained) on the **BRISC 2025** dataset.

> ⚠️ **Educational/research project only — not a medical device.** Predictions must not be used for diagnosis or treatment decisions.

---

## 📊 Results

| Split | Dice Score | IoU |
|---|---|---|
| Validation (best, epoch 19) | **0.8704** | 0.7989 |
| Test — mean (860 images) | **0.8631** | **0.7928** |
| Test — median | 0.9345 | 0.8771 |

- **Model:** `smp.Unet(encoder_name="resnet34", encoder_weights="imagenet", classes=1)`
- **Loss:** 0.5 × Dice Loss + 0.5 × BCEWithLogitsLoss
- **Training:** AdamW (lr 3e-4), CosineAnnealingLR, 25 epochs, batch 16, AMP on GPU
- **Data:** 3,344 train / 589 val / 860 test pairs, 256×256, flip + rotation augmentation
- **Dataset & trained weights** (`best_resnet34_unet.pt`) are kept on Google Drive (GitHub 100 MB limit) — the notebook fully reproduces these results.

## 🛠️ Tech Stack

`PyTorch` · `segmentation-models-pytorch` · `Albumentations` · `OpenCV` · `NumPy` · `Pillow` · `Matplotlib`

## 📁 Repository Structure

```text
Brain-Tumor-Segmentation-UNet/
├── Brain_tumor.ipynb        # Full pipeline: EDA → preprocessing → training → evaluation
├── requirements.txt
├── LICENSE
└── .gitignore
```

## 🚀 How to Run (Google Colab — recommended)

1. Open [`Brain_tumor.ipynb`](Brain_tumor.ipynb) in [Google Colab](https://colab.research.google.com/).
2. Mount your Google Drive (first cell).
3. Dataset expected at `MyDrive/brain tumor/brisc2025/segmentation_task/{train,test}/{images,masks}`.
4. Run all cells — best checkpoint (`best_resnet34_unet.pt`, by validation Dice) is saved to Drive, then test Dice/IoU are printed.

Locally: `pip install -r requirements.txt`, then adjust `PROJECT_DIR` in the notebook to your dataset path.

## 🔑 Key Learnings

- BRISC masks contained pixel values `0–7, 248–255` → binarised with `>= 128` before training.
- Median Dice (0.93) ≫ mean Dice (0.86): most cases segment very well; a few hard cases pull the mean down.
- Best validation Dice at epoch 19 — longer training gave no further gain.
- Pretrained ResNet34 encoder converged far faster than training from scratch.

## ⚠️ Limitations

- Random file-level split can leak patient slices between train/val — prefer patient-level splitting.
- Images resized 512×512 → 256×256 for training.

## 📄 License

MIT — see [LICENSE](LICENSE).
