"""Lightweight Cross-Condition Bearing RUL Prediction Pipeline.

Uses `rul-datasets` for standardized loading, windowing, and cross-condition
domain adaptation (FEMTO / XJTU-SY / Dummy), extracts lightweight time- and
frequency-domain Health Indicators (HIs), and trains a compact 1D-CNN + GRU
model suitable for real-time inference.
"""

import argparse
import os
import time
from typing import Tuple

# Point rul-datasets storage to the local `datasate/` folder before importing.
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.join(_PROJECT_ROOT, "datasate")
os.makedirs(_DATA_DIR, exist_ok=True)
os.environ.setdefault("RUL_DATASETS_DATA_ROOT", _DATA_DIR)

import lightning.pytorch as pl
import numpy as np
import scipy.stats as stats
import torch
import torch.nn as nn

import rul_datasets


def extract_bearing_health_indicators(
    x: np.ndarray, targets: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract lightweight time- and frequency-domain Health Indicators (HIs).

    Args:
        x: Vibration windows of shape `(num_windows, window_size, num_channels)`.
        targets: RUL targets of shape `(num_windows,)`.

    Returns:
        Tuple of `(feature_matrix, targets)` where `feature_matrix` has shape
        `(num_windows, 10 * num_channels)`.
    """
    eps = 1e-8
    # Time-domain features (7 per channel)
    mean_abs = np.mean(np.abs(x), axis=1)
    rms = np.sqrt(np.mean(x ** 2, axis=1))
    peak = np.max(np.abs(x), axis=1)
    p2p = np.max(x, axis=1) - np.min(x, axis=1)
    crest = peak / (rms + eps)
    shape = rms / (mean_abs + eps)
    kurt = stats.kurtosis(x, axis=1, nan_policy="omit")
    skew = stats.skew(x, axis=1, nan_policy="omit")

    # Frequency-domain features via rFFT (3 per channel)
    fft_mag = np.abs(np.fft.rfft(x, axis=1))
    freqs = np.fft.rfftfreq(x.shape[1], d=1.0)[None, :, None]
    power = fft_mag ** 2
    total_energy = np.sum(power, axis=1) + eps
    spec_mean_freq = np.sum(freqs * power, axis=1) / total_energy
    spec_rms_freq = np.sqrt(np.sum((freqs ** 2) * power, axis=1) / total_energy)

    features = np.concatenate(
        [
            rms,
            peak,
            p2p,
            crest,
            shape,
            kurt,
            skew,
            spec_mean_freq,
            spec_rms_freq,
            np.log1p(total_energy),
        ],
        axis=1,
    )
    extracted = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return extracted, targets


class LightweightBearingRULNet(pl.LightningModule):
    """Compact 1D-CNN + GRU network for real-time bearing RUL regression."""

    def __init__(self, num_features: int, hidden_dim: int = 32, lr: float = 1e-3):
        super().__init__()
        self.save_hyperparameters()
        self.conv = nn.Sequential(
            nn.Conv1d(num_features, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )
        self.loss_fn = nn.MSELoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # rul_datasets yields x with shape (batch, num_features, seq_len)
        z = self.conv(x).transpose(1, 2)
        out, _ = self.gru(z)
        last_hidden = out[:, -1, :]
        return self.head(last_hidden).squeeze(-1)

    def _shared_step(self, batch: Tuple[torch.Tensor, torch.Tensor], stage: str) -> torch.Tensor:
        x, y = batch
        y_hat = self(x)
        loss = self.loss_fn(y_hat, y.float())
        rmse = torch.sqrt(loss)
        self.log(f"{stage}_mse", loss, prog_bar=True)
        self.log(f"{stage}_rmse", rmse, prog_bar=True)
        return loss

    def training_step(self, batch, batch_idx):
        # DomainAdaptionDataModule yields (src_x, src_y, tgt_x)
        if len(batch) == 3:
            src_x, src_y, _tgt_x = batch
            return self._shared_step((src_x, src_y), "train_src")
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx, dataloader_idx: int = 0):
        return self._shared_step(batch, f"val_dl{dataloader_idx}")

    def test_step(self, batch, batch_idx, dataloader_idx: int = 0):
        return self._shared_step(batch, f"test_dl{dataloader_idx}")

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


def build_cross_condition_datamodule(
    dataset: str,
    source_fd: int,
    target_fd: int,
    batch_size: int = 32,
    hi_seq_len: int = 10,
) -> Tuple[rul_datasets.DomainAdaptionDataModule, int]:
    """Create a cross-condition DomainAdaptionDataModule and return `(dm, num_features)`."""
    if dataset == "femto":
        src_reader = rul_datasets.reader.FemtoReader(fd=source_fd, norm_rul=True)
        tgt_reader = rul_datasets.reader.FemtoReader(
            fd=target_fd, norm_rul=True, percent_broken=0.8
        )
        num_channels = 2
    elif dataset == "xjtu_sy":
        src_reader = rul_datasets.reader.XjtuSyReader(fd=source_fd, norm_rul=True)
        tgt_reader = rul_datasets.reader.XjtuSyReader(
            fd=target_fd, norm_rul=True, percent_broken=0.8
        )
        num_channels = 2
    elif dataset == "dummy":
        src_reader = rul_datasets.reader.DummyReader(fd=source_fd, window_size=5)
        tgt_reader = rul_datasets.reader.DummyReader(
            fd=target_fd, window_size=5, percent_broken=0.8
        )
        num_channels = 1
        hi_seq_len = 1
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    src_dm = rul_datasets.RulDataModule(
        src_reader,
        batch_size=batch_size,
        feature_extractor=extract_bearing_health_indicators,
        window_size=hi_seq_len,
    )
    tgt_dm = rul_datasets.RulDataModule(
        tgt_reader,
        batch_size=batch_size,
        feature_extractor=extract_bearing_health_indicators,
        window_size=hi_seq_len,
    )
    dm = rul_datasets.DomainAdaptionDataModule(src_dm, tgt_dm)
    num_features = 10 * num_channels
    return dm, num_features


def benchmark_inference(model: LightweightBearingRULNet, seq_len: int, num_features: int) -> float:
    """Measure single-sample CPU inference latency in milliseconds."""
    model.eval()
    sample = torch.randn(1, num_features, seq_len)
    with torch.no_grad():
        for _ in range(10):
            _ = model(sample)
        t0 = time.perf_counter()
        for _ in range(100):
            _ = model(sample)
        elapsed_ms = ((time.perf_counter() - t0) / 100.0) * 1000.0
    return elapsed_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Lightweight Cross-Condition Bearing RUL")
    parser.add_argument("--dataset", choices=["dummy", "femto", "xjtu_sy"], default="dummy")
    parser.add_argument("--source-fd", type=int, default=1)
    parser.add_argument("--target-fd", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hi-seq-len", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--save-ckpt", type=str, default="bearing_rul_model.pt")
    args = parser.parse_args()

    dm, num_features = build_cross_condition_datamodule(
        dataset=args.dataset,
        source_fd=args.source_fd,
        target_fd=args.target_fd,
        batch_size=args.batch_size,
        hi_seq_len=args.hi_seq_len,
    )
    dm.prepare_data()
    dm.setup()

    model = LightweightBearingRULNet(num_features=num_features)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Dataset: {args.dataset} | Source fd={args.source_fd} -> Target fd={args.target_fd}")
    print(f"Model parameters: {total_params:,} | Input shape: (B, {args.hi_seq_len}, {num_features})")

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    trainer.fit(model, datamodule=dm)
    if args.save_ckpt:
        ckpt_path = os.path.join(_PROJECT_ROOT, args.save_ckpt) if not os.path.isabs(args.save_ckpt) else args.save_ckpt
        torch.save(model.state_dict(), ckpt_path)
        print(f"Saved trained weights to: {ckpt_path}")
    test_results = trainer.test(model, datamodule=dm, verbose=False)
    latency_ms = benchmark_inference(model, args.hi_seq_len, num_features)

    print("Test results:", test_results)
    print(f"Single-sample CPU inference latency: {latency_ms:.3f} ms")


if __name__ == "__main__":
    main()
