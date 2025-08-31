
# WasteVision ♻️ — Deep Learning Waste Classifier (Streamlit+TensorFlow)

A production-ready project that trains a deep learning model to classify waste images (e.g., **cardboard, glass, metal, paper, plastic, trash**) and serves predictions via a **Streamlit** app.

---

## 🚀 Features
- Clean, modular codebase with **TensorFlow/Keras**.
- **Transfer Learning** backbones: `EfficientNetB0`, `MobileNetV2`, `ResNet50`.
- Preprocessing & **data augmentation** (flip/rotate/zoom/contrast).
- Handles **class imbalance** with **class weights**.
- **Evaluation suite**: Accuracy, Precision, Recall, F1 (macro), confusion matrix, top misclassifications.
- **Best model selection** by **val F1 (macro)**.
- **Streamlit UI** for drag‑and‑drop image classification (optionally shows **Top‑3** predictions).

---

## 📦 Project Structure
```
wastevision/
│
├─ app/
│   └─ streamlit_app.py          # Streamlit UI (loads artifacts/best_model.keras)
│
├─ artifacts/                    # Saved models, reports, figures
│   └─ (created at runtime)
│
├─ data/
│   ├─ raw/                      # Put the Kaggle dataset here (subfolders per class)
│   └─ split/                    # Auto-created train/val/test split
│
├─ scripts/
│   └─ download_kaggle.py        # Optional: download Kaggle dataset via Kaggle API
│
├─ src/
│   ├─ config.py                 # Config loader
│   ├─ data.py                   # Split, pipelines, class weights
│   ├─ models.py                 # Build transfer learning models
│   ├─ train.py                  # Train and save the best model by F1-macro
│   ├─ evaluate.py               # Evaluate, confusion matrix, reports
│   └─ eda.py                    # Class count chart, sample grid, pixel hist
│
├─ config.yaml                   # Central config (paths, hparams)
├─ requirements.txt
├─ Makefile
└─ README.md
```

---

## 📊 Datasets (pick one)
You can use **any** garbage/waste dataset that is organized as **subfolders per class**. Examples:
- **TrashNet / Garbage Classification (6 classes)** — `cardboard, glass, metal, paper, plastic, trash`
- 10 / 12-class variants (Kaggle) are also fine — the code auto-detects classes from folders.

> **Tip:** Put your dataset into `data/raw/` like:
> ```
> data/raw/
>   cardboard/
>   glass/
>   metal/
>   paper/
>   plastic/
>   trash/
> ```

If using **Kaggle**: authenticate locally (`~/.kaggle/kaggle.json`) and run:
```bash
python scripts/download_kaggle.py --dataset 'garythung/trashnet'
# or any similar dataset slug
```

---

## ⚙️ Setup
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 🧰 Workflow
1) **Place data** in `data/raw/` as subfolders per class.
2) **Split** into train/val/test & generate EDA figures:
```bash
python src/eda.py
```
3) **Train** (choose backbone: `efficientnetb0` | `mobilenetv2` | `resnet50`):
```bash
python src/train.py --model efficientnetb0
```
4) **Evaluate** on test set (+ confusion matrix & report):
```bash
python src/evaluate.py
```
5) **Serve** the Streamlit app:
```bash
streamlit run app/streamlit_app.py
```

---

## ✅ Targets (default)
- **Accuracy ≥ 85%** (with reasonable data quality/size)
- Balanced **Precision/Recall**, strong **F1 (macro)**
- Clean confusion matrix, minimal systematic confusion
- Fast inference & compact model (EfficientNetB0 default)

---

## 📝 Notes
- The training pipeline saves:
  - `artifacts/best_model.keras` (SavedModel format)
  - `artifacts/class_names.json`
  - `artifacts/history.json`
  - `artifacts/labels_split.json` (counts per split)
  - `artifacts/confusion_matrix.png` (after evaluation)
  - `artifacts/classification_report.txt`

- The model embeds **all preprocessing** (resize + normalization + backbone-specific preprocess), simplifying deployment.

---

## 🌐 Deploy on Streamlit Cloud
1. Push this project to GitHub.
2. Create a Streamlit Cloud app, set the repo.
3. **Secrets/environment**: ensure packages build (CPU TensorFlow on Linux is fine).
4. In the “Main file path”, set `app/streamlit_app.py`.
5. Upload your `artifacts/best_model.keras` and `artifacts/class_names.json` (or train on cloud with a smaller dataset).

---

## 🧪 Quick Troubleshooting
- **Out of memory while training?** Reduce `batch_size` in `config.yaml` and/or image size.
- **Kaggle download issues?** Verify `~/.kaggle/kaggle.json` permissions (`chmod 600`).
- **CUDA/GPU mismatch?** Stick to CPU TensorFlow for portability or use a Colab notebook to train, then copy the artifacts.

Happy recycling! ♻️
