import argparse
import csv
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import random
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from dataset import get_ct_splits
from quantum_circuit import SingleQubitQCVAE

# =====================================================================
# 1. UPGRADED HIGH-CAPACITY RESIDUAL CONVOLUTIONAL DECODER
# =====================================================================
class ResidualBlock2d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        
    def forward(self, x):
        res = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + res)

class ClassicalCTDecoder(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.latent_dim = latent_dim
        self.fc = nn.Linear(latent_dim, 128 * 7 * 7)
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1), # 14x14
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            ResidualBlock2d(64)
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 28x28
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            ResidualBlock2d(32)
        )
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),  # 56x56
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.final_conv = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(16, 1, kernel_size=3, padding=1),
            nn.Sigmoid() # Force values smoothly into [0, 1]
        )
    def forward(self, z):
        # z: [Batch, latent_dim]
        B = z.size(0)
        x = self.fc(z)
        x = x.view(B, 128, 7, 7)
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = F.interpolate(x, size=(50, 50), mode="bilinear", align_corners=False)
        out = self.final_conv(x)
        return out

# =====================================================================
# 2. COMPOSITE STRUCTURAL & QUANTUM INFORMATION BOTTLENECK LOSS
# =====================================================================
class QCVAELoss(nn.Module):
    def __init__(self, beta=0.0005):
        super().__init__()
        self.beta = beta
        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)
    def edge_loss(self, pred, target):
        px = F.conv2d(pred, self.sobel_x, padding=1)
        py = F.conv2d(pred, self.sobel_y, padding=1)
        tx = F.conv2d(target, self.sobel_x, padding=1)
        ty = F.conv2d(target, self.sobel_y, padding=1)
        return F.l1_loss(px, tx) + F.l1_loss(py, ty)
    def ssim_loss(self, pred, target, window_size=7):
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        kernel = torch.ones(1, 1, window_size, window_size, device=pred.device) / (window_size * window_size)
        mu_p = F.conv2d(pred, kernel, padding=window_size//2)
        mu_t = F.conv2d(target, kernel, padding=window_size//2)
        mu_p_sq = mu_p.pow(2)
        mu_t_sq = mu_t.pow(2)
        mu_pt = mu_p * mu_t
        sigma_p_sq = F.conv2d(pred * pred, kernel, padding=window_size//2) - mu_p_sq
        sigma_t_sq = F.conv2d(target * target, kernel, padding=window_size//2) - mu_t_sq
        sigma_pt = F.conv2d(pred * target, kernel, padding=window_size//2) - mu_pt 
        ssim_map = ((2 * mu_pt + C1) * (2 * sigma_pt + C2)) / ((mu_p_sq + mu_t_sq + C1) * (sigma_p_sq + sigma_t_sq + C2) + 1e-8)
        return torch.clamp(1.0 - ssim_map.mean(), 0.0, 1.0)
    def forward(self, pred, target, mu, log_var):
        mse = F.mse_loss(pred, target)
        l1 = F.l1_loss(pred, target)
        ssim = self.ssim_loss(pred, target)
        edge = self.edge_loss(pred, target)
        kld = -0.5 * torch.mean(torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=1))
        total = mse + 0.5 * l1 + 0.4 * ssim + 0.2 * edge + self.beta * kld
        return total, {
            'mse': mse.item(),
            'l1': l1.item(),
            'ssim': ssim.item(),
            'edge': edge.item(),
            'kld': kld.item()
        }

# =====================================================================
# 3. ROBUST TRAINING & CHECKPOINT MANAGEMENT PIPELINE
# =====================================================================
def _run_epoch(encoder, decoder, criterion, dataloader, device, optimizer=None):
    training = optimizer is not None
    encoder.train(training)
    decoder.train(training)
    totals = {
        "loss": 0.0,
        "mse": 0.0,
        "l1": 0.0,
        "ssim_loss": 0.0,
        "edge": 0.0,
        "kld": 0.0,
        "psnr": 0.0,
        "ssim": 0.0,
        "mae": 0.0,
    }
    sample_count = 0

    for batch in dataloader:
        gt = batch["gt"].to(device)
        sino = batch["sino"].to(device)
        batch_size = gt.size(0)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            if training:
                z, mu, log_var = encoder(sino)
            else:
                mu, log_var = encoder.encode(sino)
                z = mu
            pred = decoder(z)
            loss, components = criterion(pred, gt, mu, log_var)

            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=1.0)
                nn.utils.clip_grad_norm_(decoder.parameters(), max_norm=1.0)
                optimizer.step()

        totals["loss"] += loss.item() * batch_size
        totals["mse"] += components["mse"] * batch_size
        totals["l1"] += components["l1"] * batch_size
        totals["ssim_loss"] += components["ssim"] * batch_size
        totals["edge"] += components["edge"] * batch_size
        totals["kld"] += components["kld"] * batch_size

        if not training:
            pred_np = pred.detach().cpu().numpy()
            gt_np = gt.detach().cpu().numpy()
            for prediction, target in zip(pred_np, gt_np):
                prediction = np.clip(prediction.squeeze(), 0.0, 1.0)
                target = np.clip(target.squeeze(), 0.0, 1.0)
                totals["psnr"] += peak_signal_noise_ratio(target, prediction, data_range=1.0)
                totals["ssim"] += structural_similarity(target, prediction, data_range=1.0)
                totals["mae"] += float(np.mean(np.abs(target - prediction)))

        sample_count += batch_size

    if sample_count == 0:
        raise ValueError("Cannot run an epoch with an empty data loader.")
    return {name: value / sample_count for name, value in totals.items()}


def _save_training_figures(history, output_prefix):
    epochs = [entry["epoch"] for entry in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [entry["train_loss"] for entry in history], label="Training")
    axes[0].plot(epochs, [entry["val_loss"] for entry in history], label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="Composite loss", title="Training and validation loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].plot(epochs, [entry["val_psnr"] for entry in history], label="Validation PSNR")
    axes[1].set(xlabel="Epoch", ylabel="PSNR (dB)", title="Held-out validation PSNR")
    axes[1].grid(True, alpha=0.3)
    ssim_axis = axes[1].twinx()
    ssim_axis.plot(epochs, [entry["val_ssim"] for entry in history], color="tab:green", label="Validation SSIM")
    ssim_axis.set_ylabel("SSIM")
    handles, labels = axes[1].get_legend_handles_labels()
    ssim_handles, ssim_labels = ssim_axis.get_legend_handles_labels()
    axes[1].legend(handles + ssim_handles, labels + ssim_labels, loc="best")
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(f"{output_prefix}_training_curves.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    component_names = ("mse", "l1", "ssim_loss", "edge", "kld")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for axis, name in zip(axes.flat, component_names):
        axis.plot(epochs, [entry[f"train_{name}"] for entry in history], label="Training")
        axis.plot(epochs, [entry[f"val_{name}"] for entry in history], label="Validation")
        axis.set(xlabel="Epoch", ylabel="Unweighted component value", title=name.replace("_", " ").upper())
        axis.grid(True, alpha=0.3)
    axes.flat[-1].set_visible(False)
    axes.flat[0].legend()
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(f"{output_prefix}_loss_components.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _write_history(history, output_path):
    fields = [
        "epoch", "learning_rate",
        "train_loss", "train_mse", "train_l1", "train_ssim_loss", "train_edge", "train_kld",
        "val_loss", "val_mse", "val_l1", "val_ssim_loss", "val_edge", "val_kld",
        "val_psnr", "val_ssim", "val_mae",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as history_file:
        writer = csv.DictWriter(history_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def train_pipeline(
    epochs=15,
    batch_size=16,
    lr=0.001,
    max_samples=2000,
    checkpoint_name="qcvae_research_checkpoint.pth",
    split_seed=2025,
):
    if epochs <= 0:
        raise ValueError("epochs must be a positive integer.")
    random.seed(split_seed)
    np.random.seed(split_seed)
    torch.manual_seed(split_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(split_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Initializing Training Pipeline on device: {device}")

    train_set, val_set, test_set = get_ct_splits(max_samples=max_samples, seed=split_seed)
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = torch.utils.data.DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )
    print(
        f"[INFO] Patient-disjoint data: {len(train_set)} train, "
        f"{len(val_set)} validation, {len(test_set)} test slices."
    )

    latent_dim = 64
    encoder = SingleQubitQCVAE(latent_dim=latent_dim).to(device)
    decoder = ClassicalCTDecoder(latent_dim=latent_dim).to(device)
    criterion = QCVAELoss(beta=0.0005).to(device)
    
    optimizer = optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=lr, weight_decay=1e-5)
    start_epoch = 0
    best_loss = float("inf")
    history = []
    split_ids = {
        name: [train_set.dataset.file_list[index] for index in subset.indices]
        for name, subset in (("train", train_set), ("val", val_set), ("test", test_set))
    }
    output_prefix = os.path.splitext(checkpoint_name)[0]
    latest_checkpoint = f"{output_prefix}_latest.pth"

    if os.path.exists(latest_checkpoint):
        ckpt = torch.load(latest_checkpoint, map_location=device, weights_only=False)
        if ckpt.get("training_protocol") != "patient_disjoint_80_10_10_v1":
            raise ValueError(
                f"Cannot resume '{latest_checkpoint}': it does not contain a compatible "
                "patient-disjoint training protocol. Choose a new checkpoint name."
            )
        if ckpt.get("split_ids") != split_ids or ckpt.get("latent_dim") != latent_dim:
            raise ValueError(
                f"Cannot resume '{latest_checkpoint}' because the dataset split or model "
                "configuration differs. Choose a new checkpoint name."
            )
        if ckpt.get("batch_size") != batch_size:
            raise ValueError(
                f"Cannot resume '{latest_checkpoint}' with a different batch size. "
                "Choose a new checkpoint name for an independent run."
            )
        encoder.load_state_dict(ckpt["encoder_state_dict"])
        decoder.load_state_dict(ckpt["decoder_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = lr
        start_epoch = ckpt["epoch"] + 1
        history = ckpt["history"]
        best_loss = ckpt["best_val_loss"]
        if "python_rng_state" in ckpt:
            random.setstate(ckpt["python_rng_state"])
            np.random.set_state(ckpt["numpy_rng_state"])
            torch.set_rng_state(ckpt["torch_rng_state"])
        if start_epoch >= epochs:
            raise ValueError(
                f"Checkpoint already completed {start_epoch} epochs; set epochs greater "
                "than this value to continue training."
            )
        print(
            f"[INFO] Resuming at epoch {start_epoch + 1} with a fresh cosine "
            f"schedule from learning rate {lr:g}; best validation loss: {best_loss:.6f}"
        )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs - start_epoch, 1), eta_min=1e-5
    )
    print(f"[INFO] Training epochs {start_epoch + 1} through {epochs}.")

    for epoch in range(start_epoch, epochs):
        epoch_learning_rate = optimizer.param_groups[0]["lr"]
        train_metrics = _run_epoch(encoder, decoder, criterion, train_loader, device, optimizer)
        val_metrics = _run_epoch(encoder, decoder, criterion, val_loader, device)
        scheduler.step()
        record = {"epoch": epoch + 1, "learning_rate": epoch_learning_rate}
        record.update({f"train_{key}": value for key, value in train_metrics.items() if key not in {"psnr", "ssim", "mae"}})
        record.update({f"val_{key}": value for key, value in val_metrics.items()})
        history.append(record)

        print(
            f"[EPOCH {epoch + 1}/{epochs}] "
            f"train loss={train_metrics['loss']:.6f} | "
            f"val loss={val_metrics['loss']:.6f} | "
            f"val PSNR={val_metrics['psnr']:.3f} dB | "
            f"val SSIM={val_metrics['ssim']:.4f} | "
            f"val MAE={val_metrics['mae']:.5f} | "
            f"LR={record['learning_rate']:.7g}"
        )
        _write_history(history, f"{output_prefix}_history.csv")
        _save_training_figures(history, output_prefix)

        state = {
            "epoch": epoch,
            "latent_dim": latent_dim,
            "encoder_state_dict": encoder.state_dict(),
            "decoder_state_dict": decoder.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "best_val_loss": min(best_loss, val_metrics["loss"]),
            "training_protocol": "patient_disjoint_80_10_10_v1",
            "split_seed": split_seed,
            "max_samples": max_samples,
            "batch_size": batch_size,
            "split_ids": split_ids,
            "val_metrics": val_metrics,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
        }
        torch.save(state, latest_checkpoint)
        if val_metrics["loss"] < best_loss or not os.path.exists(checkpoint_name):
            best_loss = val_metrics["loss"]
            state["best_val_loss"] = best_loss
            torch.save(state, checkpoint_name)
            print(f"[SAVE] New best validation checkpoint: '{checkpoint_name}'")

    print("\n[COMPLETE] Training finished; the best validation checkpoint was preserved.")
    print(f"[INFO] Epoch history: {output_prefix}_history.csv")
    print(f"[INFO] Training figures: {output_prefix}_training_curves.png/.pdf")
    evaluation_command = (
        f'evaluate_pipeline.py --checkpoint "{checkpoint_name}" --split-seed {split_seed}'
    )
    if max_samples is not None:
        evaluation_command += f" --max-samples {max_samples}"
    print(
        "[INFO] After selecting the epoch count from validation metrics, run "
        f"python {evaluation_command} for the held-out test."
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the patient-disjoint QCVAE model.")
    parser.add_argument("--epochs", type=int, default=15, help="Total target epochs (supports resuming).")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--checkpoint", default="qcvae_research_checkpoint.pth")
    parser.add_argument("--split-seed", type=int, default=2025)
    args = parser.parse_args()
    train_pipeline(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.learning_rate,
        max_samples=args.max_samples,
        checkpoint_name=args.checkpoint,
        split_seed=args.split_seed,
    )
