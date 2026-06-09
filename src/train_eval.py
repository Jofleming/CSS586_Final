from __future__ import annotations
from pathlib import Path
import copy
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    f1_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
)
from tqdm import tqdm


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    count = 0

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.float().to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        bs = images.size(0)
        running_loss += loss.item() * bs
        count += bs

    return running_loss / max(count, 1)


@torch.no_grad()
def collect_probs(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    count = 0
    y_true, y_prob = [], []

    for images, labels in tqdm(loader, desc="Eval", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.float().to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)
        probs = torch.sigmoid(logits)

        bs = images.size(0)
        running_loss += loss.item() * bs
        count += bs

        y_true.extend(labels.cpu().numpy().tolist())
        y_prob.extend(probs.cpu().numpy().tolist())

    y_true = np.array(y_true).astype(int)
    y_prob = np.array(y_prob)
    loss = float(running_loss / max(count, 1))
    return loss, y_true, y_prob


def find_best_threshold(y_true, y_prob, metric="f1"):
    thresholds = np.linspace(0.1, 0.9, 81)
    best_t = 0.5
    best_score = -1.0

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)

        if metric == "recall":
            score = recall_score(y_true, y_pred, zero_division=0)
        elif metric == "balanced_acc":
            score = balanced_accuracy_score(y_true, y_pred)
        elif metric == "precision":
            score = precision_score(y_true, y_pred, zero_division=0)
        else:
            score = f1_score(y_true, y_pred, zero_division=0)

        if score > best_score:
            best_score = score
            best_t = t

    return float(best_t), float(best_score)


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None,
    }

    return metrics, y_pred


def fine_tune(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    device,
    epochs,
    output_dir,
    threshold_metric="f1",
    checkpoint_metric="auc",
    patience=4,
    freeze_encoder_epochs=0,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_precision": [],
        "val_recall": [],
        "val_f1": [],
        "val_balanced_acc": [],
        "val_auc": [],
        "val_pr_auc": [],
        "val_threshold": [],
    }

    best_score = -1.0
    best_state = None
    best_threshold = 0.5
    epochs_no_improve = 0

    if freeze_encoder_epochs > 0:
        for p in model.encoder.parameters():
            p.requires_grad = False

    for epoch in range(1, epochs + 1):
        if freeze_encoder_epochs > 0 and epoch == freeze_encoder_epochs + 1:
            for p in model.encoder.parameters():
                p.requires_grad = True

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, y_true, y_prob = collect_probs(model, val_loader, criterion, device)

        threshold, _ = find_best_threshold(y_true, y_prob, metric=threshold_metric)
        val_metrics, _ = compute_metrics(y_true, y_prob, threshold=threshold)
        val_metrics["loss"] = val_loss

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["val_precision"].append(val_metrics["precision"])
        history["val_recall"].append(val_metrics["recall"])
        history["val_f1"].append(val_metrics["f1"])
        history["val_balanced_acc"].append(val_metrics["balanced_acc"])
        history["val_auc"].append(val_metrics["auc"] if val_metrics["auc"] is not None else float("nan"))
        history["val_pr_auc"].append(val_metrics["pr_auc"] if val_metrics["pr_auc"] is not None else float("nan"))
        history["val_threshold"].append(threshold)

        if checkpoint_metric == "f1":
            score = val_metrics["f1"]
        elif checkpoint_metric == "recall":
            score = val_metrics["recall"]
        elif checkpoint_metric == "balanced_acc":
            score = val_metrics["balanced_acc"]
        elif checkpoint_metric == "pr_auc":
            score = val_metrics["pr_auc"] if val_metrics["pr_auc"] is not None else val_metrics["f1"]
        else:
            score = val_metrics["auc"] if val_metrics["auc"] is not None else val_metrics["f1"]

        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_threshold = threshold
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        auc_str = f"{val_metrics['auc']:.4f}" if val_metrics["auc"] is not None else "None"
        pr_auc_str = f"{val_metrics['pr_auc']:.4f}" if val_metrics["pr_auc"] is not None else "None"

        print(
            f"[Epoch {epoch}/{epochs}] "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} "
            f"val_prec={val_metrics['precision']:.4f} "
            f"val_rec={val_metrics['recall']:.4f} "
            f"val_f1={val_metrics['f1']:.4f} "
            f"val_bal_acc={val_metrics['balanced_acc']:.4f} "
            f"val_auc={auc_str} "
            f"val_pr_auc={pr_auc_str} "
            f"thr={threshold:.2f}"
        )

        if epochs_no_improve >= patience:
            print("Early stopping triggered.")
            break

    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())

    best_path = output_dir / "best_classifier.pt"
    torch.save(best_state, best_path)

    plt.figure()
    plt.plot(history["train_loss"], label="train_loss")
    plt.plot(history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Fine-tuning Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "finetune_history.png", dpi=200)
    plt.close()

    return history, best_path, best_threshold


@torch.no_grad()
def evaluate(model, loader, criterion, device, threshold=0.5):
    loss, y_true, y_prob = collect_probs(model, loader, criterion, device)
    metrics, y_pred = compute_metrics(y_true, y_prob, threshold=threshold)
    metrics["loss"] = loss
    metrics["threshold"] = threshold
    return metrics, y_true, y_prob, y_pred


def save_eval_plots(y_true, y_prob, y_pred, output_dir, prefix="test"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    fig, ax = plt.subplots(figsize=(5, 5))
    disp.plot(ax=ax, colorbar=False)
    ax.set_title(f"{prefix.capitalize()} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / f"{prefix}_confusion_matrix.png", dpi=200)
    plt.close(fig)

    if len(np.unique(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot(fpr, tpr, label="ROC")
        ax.plot([0, 1], [0, 1], linestyle="--")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"{prefix.capitalize()} ROC Curve")
        ax.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"{prefix}_roc_curve.png", dpi=200)
        plt.close(fig)