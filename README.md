# RFMiD Self-Supervised Retinal Classification

This project studies whether **retinal-domain self-supervised pretraining** improves downstream retinal image classification on the **RFMiD** dataset.

The final implementation uses a controlled comparison between three initialization strategies:

- `scratch` — random initialization
- `imagenet` — ImageNet-pretrained initialization
- `ssl_rfmid` — SimCLR pretraining on RFMiD training images, followed by supervised fine-tuning

The main downstream task is **binary normal-vs-abnormal retinal classification** using the `Disease_Risk` label from RFMiD.

---

## Project goal

The main research question is:

> Does self-supervised pretraining on RFMiD training images improve downstream retinal classification compared with random initialization and ImageNet pretraining?

This project is designed as a **controlled representation-learning study**:
- the downstream task stays fixed
- the encoder architecture stays fixed
- the main thing that changes is the **source of initialization**

---

## Experimental setup

### Dataset
This project uses the **RFMiD Retinal Fundus Multi-Disease Image Dataset**.

The binary task uses:

- `Disease_Risk = 0` → normal
- `Disease_Risk = 1` → abnormal

### Three conditions
The code evaluates three model conditions:

1. **Scratch**
   - ResNet encoder initialized randomly
   - trained directly on RFMiD binary labels

2. **ImageNet**
   - ResNet encoder initialized from Torchvision ImageNet weights
   - fine-tuned on the same RFMiD task

3. **SSL-RFMiD**
   - ResNet encoder first pretrained with **SimCLR**
   - only RFMiD **training images** are used during pretraining
   - labels are intentionally ignored during pretraining
   - the pretrained encoder is then fine-tuned on the binary task

### Self-supervised design
For the SSL-RFMiD condition:

- only the **training split** is used during SimCLR pretraining
- the labels in `RFMiD_Training_Labels.csv` are loaded but **not used**
- validation and test data are **never** used during pretraining

This avoids leakage and keeps the setup fair.

---

## RFMiD directory layout

Place the Kaggle RFMiD dataset under a root directory with this structure:

```text
data/
├── Training_Set/
│   └── Training_Set/
│       ├── Training/
│       └── RFMiD_Training_Labels.csv
├── Evaluation_Set/
│   └── Evaluation_Set/
│       ├── Validation/
│       └── RFMiD_Validation_Labels.csv
└── Test_Set/
    └── Test_Set/
        ├── Test/
        └── RFMiD_Testing_Labels.csv
```

The code expects the official RFMiD split:

- training: `RFMiD_Training_Labels.csv`
- validation: `RFMiD_Validation_Labels.csv`
- test: `RFMiD_Testing_Labels.csv`

---

## Environment setup

### 1. Create a virtual environment

### Windows PowerShell
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Verify PyTorch sees your GPU
```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no gpu')"
```

---

## Smoke test

Before training, run the smoke test to verify:

- CSV files are found
- image folders exist
- labels load correctly
- image files can be opened

```bash
python scripts/smoke_test.py --data-root /path/to/data
```

Example on Windows:

```powershell
python scripts\smoke_test.py --data-root "C:\Users\jorda\Documents\mastersProjects\CSS582\Final_Project"
```

---

## Running experiments

## Quick sanity-check run
This is useful to confirm the full pipeline works end to end.

```bash
python scripts/run_all.py \
  --data-root /path/to/data \
  --run-name sanity_check \
  --conditions scratch imagenet ssl_rfmid \
  --encoder resnet18 \
  --ssl-epochs 1 \
  --finetune-epochs 1
```

---

## Main comparison
This runs the full three-way comparison with the same backbone and downstream task.

```bash
python scripts/run_all.py \
  --data-root /path/to/data \
  --run-name main_seed42 \
  --conditions scratch imagenet ssl_rfmid \
  --encoder resnet18 \
  --ssl-epochs 10 \
  --finetune-epochs 10 \
  --batch-size 64 \
  --threshold-metric f1 \
  --checkpoint-metric auc \
  --freeze-encoder-epochs 2 \
  --ssl-encoder-lr 5e-5 \
  --ssl-head-lr 1e-3 \
  --seed 42
```

Repeat with other seeds such as:

- `--seed 123`
- `--seed 999`

---

## SSL ablation: screening-oriented operating point
This configuration tunes the SSL model toward **high recall / screening-style behavior**.

```bash
python scripts/run_all.py \
  --data-root /path/to/data \
  --run-name ssl_f1_seed42 \
  --conditions ssl_rfmid \
  --encoder resnet18 \
  --ssl-epochs 10 \
  --finetune-epochs 10 \
  --batch-size 64 \
  --threshold-metric f1 \
  --checkpoint-metric f1 \
  --freeze-encoder-epochs 2 \
  --ssl-encoder-lr 5e-5 \
  --ssl-head-lr 1e-3 \
  --seed 42
```

---

## SSL ablation: balanced operating point
This configuration tunes the SSL model toward **better class balance / higher precision**.

```bash
python scripts/run_all.py \
  --data-root /path/to/data \
  --run-name ssl_bal_seed42 \
  --conditions ssl_rfmid \
  --encoder resnet18 \
  --ssl-epochs 10 \
  --finetune-epochs 10 \
  --batch-size 64 \
  --threshold-metric balanced_acc \
  --checkpoint-metric balanced_acc \
  --freeze-encoder-epochs 2 \
  --ssl-encoder-lr 5e-5 \
  --ssl-head-lr 5e-4 \
  --seed 42
```

---

## Optional freeze ablation
This can be used to test how long the encoder should stay frozen during fine-tuning.

```bash
python scripts/run_all.py \
  --data-root /path/to/data \
  --run-name ssl_freeze3_seed42 \
  --conditions ssl_rfmid \
  --encoder resnet18 \
  --ssl-epochs 10 \
  --finetune-epochs 10 \
  --batch-size 64 \
  --threshold-metric f1 \
  --checkpoint-metric auc \
  --freeze-encoder-epochs 3 \
  --ssl-encoder-lr 5e-5 \
  --ssl-head-lr 1e-3 \
  --seed 42
```

---

## Output structure

The code writes outputs into:

```text
outputs/
  experiment_summary.csv
  <run_name>/
    run_config.json
    scratch/
      config.json
      metrics.json
      best_classifier.pt
      finetune_history.png
      test_confusion_matrix.png
      test_roc_curve.png
    imagenet/
      ...
    ssl_rfmid/
      config.json
      metrics.json
      best_classifier.pt
      finetune_history.png
      test_confusion_matrix.png
      test_roc_curve.png
      ssl/
        best_ssl_encoder.pt
        ssl_history.json
        ssl_history.png
```

### Important files

#### `outputs/experiment_summary.csv`
Global experiment log.  
Each run appends one row per condition. This is the main file used to build result tables later.

#### `config.json`
Condition-specific configuration used for that run.

#### `metrics.json`
Final test metrics and bookkeeping information for that condition.

#### `best_classifier.pt`
Best supervised fine-tuned model checkpoint, selected using the validation metric specified by `--checkpoint-metric`.

#### `best_ssl_encoder.pt`
Best encoder checkpoint from SimCLR pretraining.

---

## Metrics

The project reports:

- Accuracy
- Precision
- Recall
- F1
- Balanced Accuracy
- ROC-AUC
- PR-AUC
- Loss

### Threshold tuning
The binary decision threshold is selected on the **validation set**, not fixed at 0.5.

Supported threshold-tuning strategies:
- `f1`
- `recall`
- `balanced_acc`
- `precision`

### Checkpoint selection
The best model checkpoint is selected by validation performance using:
- `auc`
- `f1`
- `recall`
- `balanced_acc`
- `pr_auc`

---

## Implementation notes

### Backbone
The default encoder is `resnet18`.

Supported backbones:
- `resnet18`
- `resnet34`
- `resnet50`

### SimCLR details
The SSL pipeline uses:
- two-view augmentation
- a projection head
- NT-Xent contrastive loss
- cosine learning-rate scheduling
- mixed precision on CUDA when available

### Fine-tuning
The downstream classifier uses:
- a binary classification head
- BCEWithLogitsLoss
- optional encoder freezing for the first few epochs
- early stopping based on validation performance

### Current project scope
The main experiment is **binary normal-vs-abnormal classification**.

The full 45-condition multi-label setup was intentionally not used as the main result because:
- it is much more imbalanced
- it adds extra complexity
- it would make the initialization comparison harder to interpret

---

## Recommended experiment order

If you are reproducing the final paper experiments, the best order is:

1. **Main comparison across seeds**
   - `main_seed42`
   - `main_seed123`
   - `main_seed999`

2. **SSL F1-tuned runs across seeds**
   - `ssl_f1_seed42`
   - `ssl_f1_seed123`
   - `ssl_f1_seed999`

3. **SSL balanced runs across seeds**
   - `ssl_bal_seed42`
   - `ssl_bal_seed123`
   - `ssl_bal_seed999`

4. Optional ablations
   - freeze-encoder study
   - longer fine-tuning runs

---

## Practical interpretation

The project is designed to answer two related questions:

1. Does retinal-domain self-supervised pretraining help compared with scratch training and ImageNet transfer learning?
2. How sensitive is the SSL-RFMiD model to downstream operating-point selection?

In practice, the SSL model can be tuned toward:
- **screening-style behavior** with higher recall
- **more conservative behavior** with higher precision and better class balance

That makes threshold and checkpoint selection an important part of the experiment.

---

## Summary

This project implements a controlled retinal representation-learning experiment using RFMiD.

It compares:
- scratch training
- ImageNet-pretrained transfer learning
- retinal self-supervised pretraining with SimCLR

The main contribution of the code is a reproducible experiment pipeline that:
- keeps the downstream task fixed
- changes only the initialization strategy
- supports robust bookkeeping across seeds and ablations
- logs enough information to build the final paper tables and plots
