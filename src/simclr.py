from __future__ import annotations
from pathlib import Path
import json
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from tqdm import tqdm


def nt_xent_loss(z1, z2, temperature=0.5):
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    batch_size = z1.shape[0]

    reps = torch.cat([z1, z2], dim=0)
    sim = F.cosine_similarity(reps.unsqueeze(1), reps.unsqueeze(0), dim=2)

    mask = torch.eye(2 * batch_size, device=sim.device, dtype=torch.bool)
    sim = sim / temperature
    sim.masked_fill_(mask, -9e15)

    positives = torch.cat(
        [torch.diag(sim, batch_size), torch.diag(sim, -batch_size)],
        dim=0,
    )
    denom = torch.logsumexp(sim, dim=1)
    loss = -positives + denom
    return loss.mean()


def pretrain_simclr(model, train_loader, optimizer, device, epochs, output_dir, temperature=0.5):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    history = {"ssl_loss": []}
    best_loss = float("inf")
    best_path = output_dir / "best_ssl_encoder.pt"

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = GradScaler("cuda", enabled=(device.type == "cuda"))

    model.to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        count = 0

        pbar = tqdm(train_loader, desc=f"SSL Epoch {epoch}/{epochs}")
        for x1, x2 in pbar:
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast("cuda", enabled=(device.type == "cuda")):
                _, z1 = model(x1)
                _, z2 = model(x2)
                loss = nt_xent_loss(z1, z2, temperature=temperature)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = x1.size(0)
            running_loss += loss.item() * bs
            count += bs
            pbar.set_postfix(loss=running_loss / max(count, 1))

        epoch_loss = running_loss / max(count, 1)
        history["ssl_loss"].append(epoch_loss)

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.encoder.state_dict(), best_path)

        scheduler.step()

    plt.figure()
    plt.plot(history["ssl_loss"], label="ssl_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("SimCLR Pretraining Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "ssl_history.png", dpi=200)
    plt.close()

    with open(output_dir / "ssl_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return history, best_path