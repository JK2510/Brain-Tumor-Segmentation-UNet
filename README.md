# 🧠 Brain Tumor Segmentation using U-Net

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

Semantic segmentation of brain tumors in MRI images using U-Net — implemented **two ways**: a from-scratch PyTorch U-Net (`src/`, HDF5 data) and a pretrained ResNet34 U-Net notebook (BRISC 2025, `notebooks/`).

> ⚠️ **Educational/research project only — not a medical device.** Predictions must not be used for diagnosis or treatment decisions.

---

## 📊 Results (BRISC 2025 experiment — `notebooks/Brain_tumor.ipynb`)

Recruiters: start here. This is the fully trained & evaluated experiment.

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

`PyTorch` · `segmentation-models-pytorch` · `Albumentations` · `OpenCV` · `NumPy` · `Pillow` · `h5py` · `Matplotlib` · `Streamlit`

## 📁 Repository Structure

```text
Brain-Tumor-Segmentation-UNet/
├── notebooks/
│   └── Brain_tumor.ipynb        # BRISC 2025 ResNet34 U-Net — trained, checkpointed, evaluated
├── src/                         # From-scratch U-Net (HDF5 pipeline)
│   ├── unet.py                  # U-Net encoder–decoder with skip connections
│   ├── dataset.py               # HDF5 loader (x=image, y=mask), label mapping
│   ├── losses.py                # CrossEntropy + Dice loss
│   ├── metrics.py               # Per-class Dice / IoU
│   ├── train.py                 # Training loop, best-checkpoint saving
│   ├── evaluate.py              # Per-class evaluation
│   └── predict.py               # Single-image prediction + overlay
├── app.py                       # Streamlit demo
├── results/                     # Metrics & overlay notes (add your overlay PNG here)
├── requirements.txt
└── LICENSE
```

---

## 🚀 Experiment 1 — BRISC 2025 Notebook (main result)

1. Open [`notebooks/Brain_tumor.ipynb`](notebooks/Brain_tumor.ipynb) in Google Colab.
2. Mount Drive; dataset expected at `MyDrive/brain tumor/brisc2025/segmentation_task/{train,test}/{images,masks}`.
3. Run all cells — best checkpoint (`best_resnet34_unet.pt`, by validation Dice) is saved to Drive, then test Dice/IoU are printed.

## 🚀 Experiment 2 — From-Scratch U-Net on HDF5 Data (`src/`)

**Dataset format:** place `.h5`/`.hdf5` files under `data/`; each must contain `x` (MRI) and `y` (mask). Default labels: `0→background, 50→class 1, 100→class 2, 150→class 3` (edit `RAW_TO_CLASS` in `src/dataset.py` if yours differ).

```bash
python -m venv .venv        # Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python src/train.py --data_dir data --epochs 30 --batch_size 8   # → models/best_model.pth
python src/evaluate.py --data_dir data --checkpoint models/best_model.pth
python src/predict.py --image path/to/mri.png                   # → outputs/prediction.png
streamlit run app.py                                            # demo UI
```

> Run `train.py / evaluate.py / predict.py` from the repo root as shown — they import sibling modules in `src/`. For a valid final score, evaluate on a separate held-out test folder, not training data.

## 🔑 Key Learnings

- BRISC masks contained values `0–7, 248–255` → binarised with `>= 128` before training.
- Median Dice (0.93) ≫ mean Dice (0.86): most cases segment very well; a few hard cases pull the mean down.
- Best validation Dice at epoch 19 — longer training gave no further gain.
- From-scratch U-Net (`src/`) vs pretrained ResNet34 encoder: transfer learning converged far faster and scored higher.

## ⚠️ Limitations

- Random file-level split can leak patient slices between train/val — prefer patient-level splitting.
- HDF5 loader uses a single channel; multi-modal MRI needs loader + model changes.
- Resizes to 240×240 (`src/`, `--image_size` to change) / 256×256 (notebook).

## 📄 License

MIT — see [LICENSE](LICENSE).
