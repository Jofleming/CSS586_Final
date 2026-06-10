# RFMiD Self-Supervised Retinal Classification

This repo has my final CSS 586 project on retinal image classification using the RFMiD dataset.

The basic idea behind the project was to test whether **self-supervised pretraining on retinal images** would help on a downstream retinal screening task. I compared that against two more standard starting points:

- training from scratch
- starting from ImageNet weights

So the final comparison is between three versions of the same overall pipeline:

- `scratch` — random initialization
- `imagenet` — ImageNet-pretrained initialization
- `ssl_rfmid` — SimCLR pretraining on RFMiD training images, followed by supervised fine-tuning

The downstream task is **binary normal-vs-abnormal retinal classification** using the `Disease_Risk` label in RFMiD.

---

## What this project is about

The main question I wanted to answer was:

> If a model first learns retinal structure from retinal images without labels, does that help once it is fine-tuned for retinal disease screening?

I tried to keep the project as controlled as possible. The downstream task stays the same, the backbone stays the same, and the train/validation/test split stays the same. The main thing that changes is the **initialization strategy**.

That made it easier to interpret the results. I was not trying to show that one totally different model architecture beat another totally different model architecture. I was trying to answer a narrower question: under the same setup, what changes if the encoder starts from scratch, from ImageNet, or from retinal self-supervised pretraining?

---

## Dataset credit

This project uses the **RFMiD retinal fundus dataset**.

Kaggle dataset page used for this project:  
[Retinal Disease Classification (Kaggle)](https://www.kaggle.com/datasets/andrewmvd/retinal-disease-classification/data)

Kaggle uploader: **Andrew MVD**

The dataset itself is based on the original RFMiD publication, so if you use this project or build on it, please also credit the RFMiD dataset paper in addition to the Kaggle page.

---

## What I used from RFMiD

For this project, I used the official RFMiD split:

- training set
- validation set
- test set

I used the binary `Disease_Risk` label:

- `0` = normal
- `1` = abnormal

I did **not** use the full multi-label disease setup as the main task. I thought about it early on, but for this project I wanted a cleaner experiment. The binary task made it much easier to compare initialization strategies without adding a bunch of extra moving parts.

---

## How the self-supervised part works

For the `ssl_rfmid` condition, the encoder is first pretrained with **SimCLR** using only the RFMiD training images.

Important detail:

- only the training images are used during SSL pretraining
- the labels are loaded from the training CSV, but ignored during that stage
- validation and test images are **not** used during pretraining

After that, the pretrained encoder is moved into the supervised classifier and fine-tuned on the binary task.

So the project is really comparing three different starting points for the same downstream classification problem.

---

## Expected dataset layout

The code expects the extracted dataset to look like this:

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

So in practice, the code expects:
- training images + training labels
- validation images + validation labels
- test images + test labels

---

## Environment setup

I ran this locally on Windows with a virtual environment.

### Create a venv

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Check that PyTorch sees your GPU

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no gpu')"
```

---

## Smoke test

Before running the actual experiments, I recommend doing the smoke test first.

This checks that:
- the CSV files are found
- the image folders exist
- labels load correctly
- images can be opened

```bash
python scripts/smoke_test.py --data-root /path/to/data
```

Example on Windows:

```powershell
python scripts\smoke_test.py --data-root "C:\Users\jorda\Documents\mastersProjects\CSS582\Final_Project"
```

---

## Main conditions

These are the three conditions used in the final comparison.

### 1. Scratch
- ResNet encoder starts from random weights
- trained directly on RFMiD binary labels

### 2. ImageNet
- ResNet encoder starts from Torchvision ImageNet weights
- fine-tuned on the same binary task

### 3. SSL-RFMiD
- ResNet encoder is first pretrained with SimCLR on RFMiD training images
- labels are ignored during that stage
- the encoder is then fine-tuned on the binary task

---

## Running the code

## Sanity-check run

This is the fastest way to confirm the full pipeline works end to end.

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

This is the main experiment used in the paper.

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

Repeat that same run for:
- `--seed 123`
- `--seed 999`

Those three runs are used for the main mean/std comparison.

---

## SSL operating-point runs

One of the more interesting things in this project was that the SSL model behaved pretty differently depending on how the validation threshold was chosen.

### F1-tuned SSL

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

This version tends to act more like a screening model:
- higher recall
- more aggressive abnormal predictions

### Balanced-accuracy-tuned SSL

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

This version is more conservative:
- better precision
- better class balance
- lower recall

---

## Optional ablations

I also ran a few smaller ablations to better understand the SSL branch.

### Freeze-encoder ablation

This tests how long the encoder should stay frozen during fine-tuning:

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

### Longer fine-tuning

I also tried 20 supervised epochs to see if just training longer helped:

```bash
python scripts/run_all.py \
  --data-root /path/to/data \
  --run-name ssl_f1_ft20_seed42 \
  --conditions ssl_rfmid \
  --encoder resnet18 \
  --ssl-epochs 10 \
  --finetune-epochs 20 \
  --batch-size 64 \
  --threshold-metric f1 \
  --checkpoint-metric auc \
  --freeze-encoder-epochs 2 \
  --ssl-encoder-lr 5e-5 \
  --ssl-head-lr 5e-4 \
  --seed 42
```

---

## Output structure

The code writes outputs into `outputs/` with one folder per run.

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

---

## Files that matter most

### `outputs/experiment_summary.csv`
This is probably the most useful file once you start doing multiple runs.

Each run appends a row here, which makes it easier to:
- compare seeds
- compute mean/std
- build tables for the paper
- keep track of thresholds and metrics

### `config.json`
Settings used for a single condition in a single run.

### `metrics.json`
Final test metrics for that condition.

### `best_classifier.pt`
Saved supervised model checkpoint.

### `best_ssl_encoder.pt`
Saved encoder from SimCLR pretraining.

---

## Metrics reported

The project reports:
- Accuracy
- Precision
- Recall
- F1
- Balanced Accuracy
- ROC-AUC
- PR-AUC
- Loss

Because RFMiD is imbalanced, I would not rely on accuracy by itself.

One of the things that became clear while doing this project was that a model can look decent on one metric and still behave badly overall. That is a big reason balanced accuracy ended up mattering so much in the final analysis.

---

## Threshold tuning

The final binary threshold is **not fixed at 0.5**.

Instead, the code searches for a threshold on the validation split.

Supported threshold objectives:
- `f1`
- `recall`
- `balanced_acc`
- `precision`

This ended up being one of the most important parts of the project. The SSL model in particular changed a lot depending on how the threshold was chosen.

---

## Checkpoint selection

The best model checkpoint is selected using validation performance.

Supported checkpoint metrics:
- `auc`
- `f1`
- `recall`
- `balanced_acc`
- `pr_auc`

---

## Backbone and model notes

Default encoder:
- `resnet18`

Supported encoders:
- `resnet18`
- `resnet34`
- `resnet50`

The final paper experiments were all done with **ResNet-18**, mostly because I wanted to keep the comparison controlled and manageable.

---

## What the SimCLR branch includes

The SSL pipeline uses:
- two-view augmentation
- a projection head
- NT-Xent contrastive loss
- cosine LR scheduling
- mixed precision on CUDA when available

The retinal augmentations were intentionally kept milder than a typical natural-image SimCLR setup, because aggressive crops or strong color changes can distort important retinal structure.

---

## What the supervised stage includes

Fine-tuning uses:
- a binary classifier head
- `BCEWithLogitsLoss`
- optional encoder freezing for the first few epochs
- validation-based threshold tuning
- checkpoint selection based on validation metrics

---

## Recommended run order

If you want to reproduce the final paper experiments, this is the order I would use:

### 1. Main comparison
- `main_seed42`
- `main_seed123`
- `main_seed999`

### 2. SSL F1-tuned runs
- `ssl_f1_seed42`
- `ssl_f1_seed123`
- `ssl_f1_seed999`

### 3. SSL balanced-accuracy runs
- `ssl_bal_seed42`
- `ssl_bal_seed123`
- `ssl_bal_seed999`

### 4. Optional ablations
- freeze-encoder runs
- longer fine-tuning runs

---

## What the project ended up showing

The short version is:

- ImageNet was the strongest overall baseline
- retinal self-supervised pretraining still helped compared with scratch
- the SSL model was especially interesting because it could be pushed toward different behaviors depending on threshold tuning
- in screening-style settings, the SSL model’s high recall was useful
- in more conservative settings, balanced-accuracy tuning changed the tradeoff a lot

---

## Final note

What I’m happiest with is that by the end it could:
- run all three conditions cleanly
- save metrics and plots automatically
- support multi-seed comparisons
- support targeted ablations
- generate enough outputs to write the final paper from recorded runs instead of from memory

If you use or build on this repo, please make sure to credit the RFMiD dataset and the Kaggle distribution page linked above.
