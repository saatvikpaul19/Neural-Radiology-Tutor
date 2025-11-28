# Explainable Chest X-Ray Diagnosis (NIH + IU)

Multi-label chest X-ray classification and report analysis using a **DenseNet-121 + GRU multitask model**, evaluated on **NIH ChestXray14** and **IU X-Ray**.  
This repo contains:

- Training scripts for **baseline** and **class-balanced** models  
- Threshold tuning and IU generalization experiments  
- Confusion-matrix / ROC comparison figures  
- A **Streamlit app** (`app.py`) to run interactive inference

---

## 1. Repository Structure

```text
ML_PROJECT/
├── checkpoints/
│   ├── best_multitask.pt              # Initial multitask model (NIH)
│   ├── best_multitask_balanced.pt     # Multitask + POS weights (final model)
│   ├── best_multitask_baseline.pt     # Baseline multitask model
│   ├── label_thresholds.npy           # Tuned per-label decision thresholds
│   ├── vocab.pkl                      # Vocabulary for text/GRU branch
│   └── xray_class_weights.best.hdf5   # Learned POS/class weights on NIH
│
├── dataset/                           # (optional) Local symlink/copy to datasets
│   └── ...                            # (paths are configured in config.py)
│
├── figures/
│   ├── iu_roc_curves.png
│   ├── all_confusion_matrices_grid.png
│   ├── confusion_matrices/
│   └── iu_comparison_best/
│       ├── confusion_matrices/
│       └── roc_comparison.png
│
├── app.py                     # Streamlit UI for inference + explanation
├── check_effusion_bias.py     # Effusion subgroup / bias analysis
├── config.py                  # Central config (paths, hyperparams, labels)
├── datasets.py                # PyTorch Dataset/Dataloader utilities
├── evaluate_iu_metrics.py     # Evaluate models on IU X-Ray
├── finetune_multitask_on_nih.py  # (if used) extra NIH finetuning
├── iu_baseline_vs_densenet_best_cells.ipynb  # IU comparison notebook
├── IU_EDA.ipynb               # IU dataset EDA
├── iu_prepare.py              # IU preprocessing / split creation
├── metrics.py                 # Metric helpers (AUC, F1, etc.)
├── model.py                   # Multitask model definitions (DenseNet-121+GRU)
├── nih_dataset.py             # NIH-specific dataset utilities
├── NIH_EDA.ipynb              # NIH dataset EDA
├── nih_prepare.py             # NIH preprocessing / split creation
├── train_multitask_balanced.py  # POS-weighted balanced training
├── train_multitask.py         # Initial multitask training (NIH)
├── train_nih_classifier.py    # NIH image-only baseline classifier
├── tune_thresholds.py         # Threshold search → label_thresholds.npy
├── utils.py                   # Logging, seeding, misc helpers
├── vocab.py                   # Vocabulary building utilities
└── xai.py                     # Explainability (e.g., Grad-CAM) utilities
```

### Checkpoints Summary

- `best_multitask.pt`  
  Initial DenseNet-121 + GRU multitask model trained on NIH.

- `xray_class_weights.best.hdf5`  
  Positive-class / class-balancing weights learned on NIH for the multitask model.

- `best_multitask_balanced.pt`  
  Retrained **POS-weighted** multitask model (final, best performing).

- `best_multitask_baseline.pt`  
  Baseline multitask model without POS re-weighting.

- `label_thresholds.npy`  
  Per-label probability thresholds found via validation search.

- `vocab.pkl`  
  Vocabulary for text encoder (IU reports).

---

## 2. Setup

### 2.1. Clone the Repository

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>   # ML_PROJECT
```

### 2.2. Create a Virtual Environment (Recommended)

**Linux / macOS**

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt   # if present
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt   # if present
```

If you don’t have `requirements.txt`, install the core libraries manually:

```bash
pip install torch torchvision torchaudio
pip install numpy pandas scikit-learn matplotlib seaborn pillow tqdm pyyaml streamlit kagglehub
```

> A CUDA-enabled GPU is strongly recommended for training.

---

## 3. Data Preparation (Downloading from Kaggle)

📌 **Important:** The datasets are **not** stored in this GitHub repo because of size and licensing.  
Each user must download them locally before running any training/evaluation.

We use [`kagglehub`](https://github.com/Kaggle/kagglehub) to download:

- **NIH ChestXray14**: `nih-chest-xrays/data`  
- **IU X-Ray (Indiana University)**: `raddar/chest-xrays-indiana-university`

### 3.1. Prerequisites for Kaggle Download

1. Create a Kaggle account and accept the terms of use for both datasets.  
2. Install `kagglehub` (already in the command above):

   ```bash
   pip install kagglehub
   ```

3. Make sure your Kaggle API credentials are configured (see Kaggle’s docs).

### 3.2. Download NIH ChestXray14

Run the following code once in a Python shell / notebook from the project directory:

```python
import kagglehub

# Download latest version of NIH ChestXray14
path = kagglehub.dataset_download("nih-chest-xrays/data")
print("Path to NIH dataset files:", path)
```

`path` will be something like:

```text
/home/<user>/.cache/kagglehub/datasets/nih-chest-xrays/data/<version>/
```

You have two options:

- **Option A (recommended):** Update the NIH paths in `config.py` to point directly to this `path`.  
- **Option B:** Copy/symlink the downloaded folder into `dataset/NIH/`, e.g.:

  ```bash
  mkdir -p dataset/NIH
  cp -r /home/<user>/.cache/kagglehub/datasets/nih-chest-xrays/data/<version>/* dataset/NIH/
  ```

Then run the NIH preparation script:

```bash
python nih_prepare.py
```

This will create train/val/test splits and any processed CSV files needed by the training scripts.

### 3.3. Download IU X-Ray Dataset

Similarly, download the **Indiana University Chest X-Ray** dataset:

```python
import kagglehub

# Download latest version of IU X-Ray dataset
path = kagglehub.dataset_download("raddar/chest-xrays-indiana-university")
print("Path to IU dataset files:", path)
```

Again, either:

- Point IU paths in `config.py` directly to this `path`, or  
- Copy/symlink the folder into `dataset/IU/`, for example:

  ```bash
  mkdir -p dataset/IU
  cp -r /home/<user>/.cache/kagglehub/datasets/raddar/chest-xrays-indiana-university/<version>/* dataset/IU/
  ```

Then run:

```bash
python iu_prepare.py
```

This step:

- Builds IU train/val/test splits  
- Prepares metadata/CSV files  
- (If needed) builds the vocabulary (`vocab.pkl`) used by the text/GRU branch.

---

## 4. Training

All hyperparameters (batch size, LR, epochs, data paths, label names, etc.) are configured in `config.py`.  
If a script exposes CLI flags, you can inspect them via:

```bash
python <script_name>.py --help
```

### 4.1. Train NIH Baseline Classifier

This is an image-only baseline trained on NIH.

```bash
python train_nih_classifier.py
```

Outputs:

- Baseline model checkpoint (often saved in `checkpoints/`)
- Basic metrics for NIH (AUC, F1, etc.)

### 4.2. Train Initial Multitask Model (best_multitask.pt)

Multitask model = DenseNet-121 image encoder + GRU (or similar) text encoder.

```bash
python train_multitask.py
```

This:

- Uses NIH (and optionally IU) according to `config.py`
- Trains the multitask model **without** positive-class re-weighting
- Saves the best checkpoint as:

  ```text
  checkpoints/best_multitask.pt
  ```

During/after this run, NIH-based class weights are learned and stored as:

```text
checkpoints/xray_class_weights.best.hdf5
```

### 4.3. Train POS-Weighted Multitask Model (best_multitask_balanced.pt)

This stage retrains / fine-tunes the multitask model using **positive-class (POS) weights** to better handle class imbalance.

```bash
python train_multitask_balanced.py
```

Internally it typically:

- Loads `best_multitask.pt` as initialization
- Loads `xray_class_weights.best.hdf5` for class weights
- Trains with weighted loss on NIH
- Saves the final model as:

  ```text
  checkpoints/best_multitask_balanced.pt
  ```

This is the **primary model** used for most of the final results.

### 4.4. Train/Compare Baseline Multitask Model (best_multitask_baseline.pt)

If you want to explicitly regenerate the baseline multitask checkpoint:

```bash
python train_multitask.py  # or a separate baseline config branch inside the script
```

The training script will save a baseline version to:

```text
checkpoints/best_multitask_baseline.pt
```

(Depending on how you set flags/config.)

---

## 5. Threshold Tuning

To convert probabilities into binary labels, per-disease thresholds are tuned on a validation set.

```bash
python tune_thresholds.py
```

This script:

- Loads validation predictions from the trained model(s)
- Searches thresholds per label (e.g., maximizing F1 or Youden’s J)
- Saves them to:

```text
checkpoints/label_thresholds.npy
```

These thresholds are later used for:

- Final metrics
- Confusion matrices
- The Streamlit demo (`app.py`)

---

## 6. Evaluation & Analysis

### 6.1. NIH Evaluation (within training scripts)

Training scripts log NIH metrics (AUC, F1, etc.).  
Confusion matrices and ROC curves for NIH are stored in `figures/` and subfolders:

- `figures/all_confusion_matrices_grid.png` – combined grid for all labels  
- `figures/confusion_matrices/` – per-class confusion matrices

### 6.2. IU Generalization Metrics

To evaluate how NIH-trained models generalize to IU X-Ray:

```bash
python evaluate_iu_metrics.py
```

This loads a chosen checkpoint (by default often `best_multitask_balanced.pt`), runs inference on IU, and outputs:

- Per-disease AUC and F1  
- Combined IU ROC curves:

  ```text
  figures/iu_roc_curves.png
  figures/iu_comparison_best/roc_comparison.png
  ```

- IU confusion matrices:

  ```text
  figures/iu_comparison_best/confusion_matrices/
  ```

### 6.3. Effusion Bias Check

To analyze potential bias for **Effusion** (e.g., across subgroups):

```bash
python check_effusion_bias.py
```

This script uses saved predictions/labels to compare effusion performance across predefined strata (age/sex/etc.; see inside the script).

### 6.4. Explainability (XAI)

To generate saliency maps / Grad-CAM or similar visual explanations:

```bash
python xai.py
```

This script typically:

- Loads a trained checkpoint (usually `best_multitask_balanced.pt`)
- Runs inference on selected test images
- Saves heatmaps/overlays to `figures/` or a subfolder, for qualitative inspection.

---

## 7. Notebooks

You can open the notebooks for EDA and qualitative comparison:

```bash
jupyter notebook
```

Key notebooks:

- `NIH_EDA.ipynb` – Label distribution, train/val/test splits, examples  
- `IU_EDA.ipynb` – IU dataset analysis  
- `iu_baseline_vs_densenet_best_cells.ipynb` – Detailed IU comparison between baseline and DenseNet-based models

These notebooks reproduce the figures and tables used in the project report.

---

## 8. Running the Streamlit App

The **Streamlit UI** in `app.py` wraps the trained model and thresholds into an interactive demo.

### 8.1. Start the App

From the project root:

```bash
streamlit run app.py
```

Streamlit will display a local URL (e.g., `http://localhost:8501`). Open it in your browser.

### 8.2. What the App Does

Depending on how `app.py` is configured (see the file for details), the app typically:

- Loads:
  - `checkpoints/best_multitask_balanced.pt` (default model)
  - `checkpoints/vocab.pkl` (for text encoder, if used)
  - `checkpoints/label_thresholds.npy` (for decision making)
- Lets you:
  - Upload a **chest X-ray image** (and optionally a report)
  - View **per-disease probabilities** for the 14 chest pathologies
  - See which diseases are classified as **positive** (using tuned thresholds)
  - Optionally visualize **explanations** (e.g., heatmaps via `xai.py` utilities)
  - Show example images from the test set for quick inspection

If you want the app to use a different checkpoint (e.g., `best_multitask_baseline.pt`), update the model path near the top of `app.py`.

---

## 9. Reproducing the Project Report

In rough order, the steps to fully reproduce the report are:

1. **Prepare data**  
   - Download NIH + IU datasets using `kagglehub` (Section 3)  
   - `python nih_prepare.py`  
   - `python iu_prepare.py`

2. **Train models**  
   - `python train_nih_classifier.py`  
   - `python train_multitask.py`  
   - `python train_multitask_balanced.py`

3. **Tune thresholds**  
   - `python tune_thresholds.py`

4. **Evaluate & analyze**  
   - `python evaluate_iu_metrics.py`  
   - `python check_effusion_bias.py`  
   - `python xai.py` (for visual explanations)  

5. **Inspect generated figures** in `figures/`  
   - `iu_roc_curves.png`, `iu_comparison_best/roc_comparison.png`  
   - `all_confusion_matrices_grid.png` and sub-folders

6. **Launch demo app**  
   - `streamlit run app.py`

This completes the full pipeline from dataset download and preparation through training, evaluation, and interactive visualization.
