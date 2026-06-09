from __future__ import annotations
import sys
from pathlib import Path
from datetime import datetime

sys.path.append(str(Path(__file__).resolve().parents[1]))

import argparse
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.config import get_rfmid_paths
from src.rfmid_dataset import RFMiDBinaryDataset
from src.transforms import get_ssl_transform, get_train_transform, get_eval_transform
from src.models import build_resnet_encoder, SimCLRModel, BinaryClassifier
from src.simclr import pretrain_simclr
from src.train_eval import fine_tune, evaluate, save_eval_plots
from src.utils import seed_everything, save_json, append_summary_row, device_string


def make_loaders(paths, img_size, batch_size, num_workers):
    ssl_dataset = RFMiDBinaryDataset(
        paths["train_csv"],
        paths["train_img_dir"],
        transform=get_ssl_transform(img_size),
        use_labels=False,
    )
    train_dataset = RFMiDBinaryDataset(
        paths["train_csv"],
        paths["train_img_dir"],
        transform=get_train_transform(img_size),
        use_labels=True,
    )
    val_dataset = RFMiDBinaryDataset(
        paths["val_csv"],
        paths["val_img_dir"],
        transform=get_eval_transform(img_size),
        use_labels=True,
    )
    test_dataset = RFMiDBinaryDataset(
        paths["test_csv"],
        paths["test_img_dir"],
        transform=get_eval_transform(img_size),
        use_labels=True,
    )

    pin = torch.cuda.is_available()

    ssl_loader = DataLoader(
        ssl_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        drop_last=True,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )

    return ssl_loader, train_loader, val_loader, test_loader, train_dataset


def build_optimizer(classifier, condition, args):
    if condition == "scratch":
        return torch.optim.AdamW(
            classifier.parameters(),
            lr=args.scratch_lr,
            weight_decay=args.weight_decay,
        )

    if condition == "imagenet":
        return torch.optim.AdamW(
            [
                {"params": classifier.encoder.parameters(), "lr": args.imagenet_encoder_lr},
                {"params": classifier.head.parameters(), "lr": args.imagenet_head_lr},
            ],
            weight_decay=args.weight_decay,
        )

    if condition == "ssl_rfmid":
        return torch.optim.AdamW(
            [
                {"params": classifier.encoder.parameters(), "lr": args.ssl_encoder_lr},
                {"params": classifier.head.parameters(), "lr": args.ssl_head_lr},
            ],
            weight_decay=args.weight_decay,
        )

    raise ValueError(f"Unknown condition: {condition}")


def run_condition(condition, args, paths, device):
    out_dir = Path(args.output_root) / args.run_name / condition
    out_dir.mkdir(parents=True, exist_ok=True)

    ssl_loader, train_loader, val_loader, test_loader, train_dataset = make_loaders(
        paths, args.img_size, args.batch_size, args.num_workers
    )

    if condition == "imagenet":
        encoder, feat_dim = build_resnet_encoder(args.encoder, pretrained=True)
    else:
        encoder, feat_dim = build_resnet_encoder(args.encoder, pretrained=False)

    ssl_history = None
    best_ssl_path = None

    if condition == "ssl_rfmid":
        simclr_model = SimCLRModel(
            encoder,
            feat_dim,
            proj_hidden=args.proj_hidden,
            proj_out=args.proj_out,
        )

        ssl_optimizer = torch.optim.AdamW(
            simclr_model.parameters(),
            lr=args.ssl_lr,
            weight_decay=args.weight_decay,
        )

        ssl_history, best_ssl_path = pretrain_simclr(
            simclr_model,
            ssl_loader,
            ssl_optimizer,
            device,
            args.ssl_epochs,
            out_dir / "ssl",
            temperature=args.temperature,
        )

        encoder.load_state_dict(torch.load(best_ssl_path, map_location="cpu"))

    classifier = BinaryClassifier(encoder, feat_dim, dropout=args.dropout).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = build_optimizer(classifier, condition, args)

    freeze_encoder_epochs = 0
    if condition == "ssl_rfmid":
        freeze_encoder_epochs = args.freeze_encoder_epochs

    history, best_path, best_threshold = fine_tune(
        classifier,
        train_loader,
        val_loader,
        optimizer,
        criterion,
        device,
        args.finetune_epochs,
        out_dir,
        threshold_metric=args.threshold_metric,
        checkpoint_metric=args.checkpoint_metric,
        patience=args.patience,
        freeze_encoder_epochs=freeze_encoder_epochs,
    )

    classifier.load_state_dict(torch.load(best_path, map_location=device))

    test_metrics, y_true, y_prob, y_pred = evaluate(
        classifier,
        test_loader,
        criterion,
        device,
        threshold=best_threshold,
    )

    save_eval_plots(y_true, y_prob, y_pred, out_dir, prefix="test")

    config_payload = {
        "run_name": args.run_name,
        "condition": condition,
        "seed": args.seed,
        "encoder": args.encoder,
        "img_size": args.img_size,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "ssl_epochs": args.ssl_epochs,
        "finetune_epochs": args.finetune_epochs,
        "ssl_lr": args.ssl_lr,
        "weight_decay": args.weight_decay,
        "temperature": args.temperature,
        "proj_hidden": args.proj_hidden,
        "proj_out": args.proj_out,
        "dropout": args.dropout,
        "threshold_metric": args.threshold_metric,
        "checkpoint_metric": args.checkpoint_metric,
        "freeze_encoder_epochs": freeze_encoder_epochs,
        "scratch_lr": args.scratch_lr,
        "imagenet_encoder_lr": args.imagenet_encoder_lr,
        "imagenet_head_lr": args.imagenet_head_lr,
        "ssl_encoder_lr": args.ssl_encoder_lr,
        "ssl_head_lr": args.ssl_head_lr,
        "device": str(device),
    }
    save_json(config_payload, out_dir / "config.json")

    metrics_payload = {
        "run_name": args.run_name,
        "condition": condition,
        "encoder": args.encoder,
        "device": str(device),
        "seed": args.seed,
        "best_threshold": best_threshold,
        "threshold_metric": args.threshold_metric,
        "checkpoint_metric": args.checkpoint_metric,
        "test_metrics": test_metrics,
        "train_class_counts": train_dataset.class_counts(),
        "num_train_samples": train_dataset.num_samples(),
        "best_classifier_path": str(best_path),
        "best_ssl_encoder_path": str(best_ssl_path) if best_ssl_path is not None else None,
    }
    save_json(metrics_payload, out_dir / "metrics.json")

    summary_row = {
        "run_name": args.run_name,
        "condition": condition,
        "seed": args.seed,
        "encoder": args.encoder,
        "ssl_epochs": args.ssl_epochs,
        "finetune_epochs": args.finetune_epochs,
        "batch_size": args.batch_size,
        "threshold_metric": args.threshold_metric,
        "checkpoint_metric": args.checkpoint_metric,
        "freeze_encoder_epochs": freeze_encoder_epochs,
        "best_threshold": best_threshold,
        "accuracy": test_metrics["accuracy"],
        "precision": test_metrics["precision"],
        "recall": test_metrics["recall"],
        "f1": test_metrics["f1"],
        "balanced_acc": test_metrics["balanced_acc"],
        "auc": test_metrics["auc"],
        "pr_auc": test_metrics["pr_auc"],
        "loss": test_metrics["loss"],
    }

    append_summary_row(
        Path(args.output_root) / "experiment_summary.csv",
        summary_row,
    )

    print(f"\n=== {condition.upper()} TEST METRICS ===")
    for k, v in test_metrics.items():
        print(f"{k}: {v}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--output-root", type=str, default="outputs")
    parser.add_argument("--run-name", type=str, default=None)

    parser.add_argument(
        "--encoder",
        type=str,
        default="resnet18",
        choices=["resnet18", "resnet34", "resnet50"],
    )

    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)

    parser.add_argument("--ssl-epochs", type=int, default=10)
    parser.add_argument("--finetune-epochs", type=int, default=10)
    parser.add_argument("--ssl-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--proj-hidden", type=int, default=512)
    parser.add_argument("--proj-out", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)

    parser.add_argument(
        "--threshold-metric",
        type=str,
        default="f1",
        choices=["f1", "recall", "balanced_acc", "precision"],
    )

    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--checkpoint-metric",
        type=str,
        default="auc",
        choices=["auc", "f1", "recall", "balanced_acc", "pr_auc"],
    )

    parser.add_argument("--freeze-encoder-epochs", type=int, default=2)
    parser.add_argument("--scratch-lr", type=float, default=1e-3)
    parser.add_argument("--imagenet-encoder-lr", type=float, default=1e-4)
    parser.add_argument("--imagenet-head-lr", type=float, default=1e-3)
    parser.add_argument("--ssl-encoder-lr", type=float, default=5e-5)
    parser.add_argument("--ssl-head-lr", type=float, default=1e-3)

    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["scratch", "imagenet", "ssl_rfmid"],
        choices=["scratch", "imagenet", "ssl_rfmid"],
    )

    args = parser.parse_args()

    if args.run_name is None:
        args.run_name = datetime.now().strftime("%Y%m%d_%H%M%S")

    seed_everything(args.seed)
    device = torch.device(device_string())
    print(f"Using device: {device}")
    print(f"Run name: {args.run_name}")

    paths = get_rfmid_paths(args.data_root)
    for name, p in paths.items():
        if not Path(p).exists():
            raise FileNotFoundError(f"Missing required path: {name} -> {p}")

    run_root = Path(args.output_root) / args.run_name
    run_root.mkdir(parents=True, exist_ok=True)

    save_json(vars(args), run_root / "run_config.json")

    for condition in args.conditions:
        run_condition(condition, args, paths, device)


if __name__ == "__main__":
    main()