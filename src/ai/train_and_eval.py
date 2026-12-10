"""Full training, ablation, inverse design, and exact-TMM physical verification pipeline.

Runs on GPU (CUDA) if available, otherwise CPU.
Outputs all quantitative metrics and arrays to results/ai/ for paper tables & figures.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.ai.models import (
    ForwardCNN1D,
    ForwardMLP,
    InverseGenerator,
    straight_through_binarize,
)
from src.physics.tmm import (
    compute_bloch_dispersion,
    compute_half_trace_batch,
    compute_transmission_spectrum,
    extract_bandgaps,
)


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def spectrum_metrics(y_true: np.ndarray, y_pred: np.ndarray, thresh: float = 0.05) -> Dict[str, float]:
    """Compute MAE, RMSE, R^2, and Bandgap IoU (where alpha*a > thresh)."""
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot

    mask_t = y_true > thresh
    mask_p = y_pred > thresh
    inter = np.logical_and(mask_t, mask_p).sum(axis=1)
    union = np.logical_or(mask_t, mask_p).sum(axis=1)
    # Handle edge case where union == 0
    iou = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "bandgap_iou": float(np.mean(iou)),
    }


def train_forward_model(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    epochs: int = 80,
    batch_size: int = 256,
    lr: float = 2e-3,
) -> Tuple[nn.Module, Dict[str, List[float]], float]:
    model = model.to(device)
    ds_tr = TensorDataset(torch.from_numpy(x_train).float(), torch.from_numpy(y_train).float())
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)
    x_v = torch.from_numpy(x_val).float().to(device)
    y_v = torch.from_numpy(y_val).float().to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val = float("inf")
    best_state = None
    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}

    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        tr_loss_sum = 0.0
        n_seen = 0
        for bx, by in dl_tr:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            pred = model(bx)
            loss = F.mse_loss(pred, by)
            loss.backward()
            opt.step()
            tr_loss_sum += float(loss.item()) * len(bx)
            n_seen += len(bx)
        sched.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(F.mse_loss(model(x_v), y_v).item())
        history["train_loss"].append(tr_loss_sum / n_seen)
        history["val_loss"].append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, train_time


@torch.no_grad()
def eval_forward_model(
    model: nn.Module,
    x_test: np.ndarray,
    y_test: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, Dict[str, float], float]:
    model.eval()
    x_t = torch.from_numpy(x_test).float().to(device)
    # Warmup
    _ = model(x_t[:32])
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    preds = model(x_t).cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_ms_per_1k = (time.perf_counter() - t0) / len(x_test) * 1000.0 * 1000.0
    metrics = spectrum_metrics(y_test, preds)

    # Also test cyclic-shift robustness on shifted test set
    x_shifted = np.roll(x_test, shift=7, axis=1)
    preds_shift = model(torch.from_numpy(x_shifted).float().to(device)).cpu().numpy()
    shift_diff = float(np.mean(np.abs(preds - preds_shift)))
    metrics["cyclic_shift_mae"] = shift_diff
    metrics["params"] = int(sum(p.numel() for p in model.parameters()))
    metrics["infer_ms_per_1k"] = infer_ms_per_1k
    return preds, metrics, infer_ms_per_1k


def train_direct_inverse(
    x_train: np.ndarray,
    y_train: np.ndarray,
    device: torch.device,
    epochs: int = 80,
    batch_size: int = 256,
) -> InverseGenerator:
    model = InverseGenerator(in_dim=y_train.shape[1], seq_len=x_train.shape[1]).to(device)
    ds = TensorDataset(torch.from_numpy(y_train).float(), torch.from_numpy(x_train).float())
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        model.train()
        for by, bx in dl:
            by, bx = by.to(device), bx.to(device)
            opt.zero_grad()
            logits = model(by)
            loss = F.binary_cross_entropy_with_logits(logits, bx)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


def train_tandem_inverse(
    surrogate: nn.Module,
    y_train: np.ndarray,
    y_val: np.ndarray,
    seq_len: int,
    device: torch.device,
    epochs: int = 120,
    batch_size: int = 256,
) -> InverseGenerator:
    surrogate.eval()
    for p in surrogate.parameters():
        p.requires_grad_(False)

    gen = InverseGenerator(in_dim=y_train.shape[1], seq_len=seq_len).to(device)
    ds = TensorDataset(torch.from_numpy(y_train).float())
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    y_v = torch.from_numpy(y_val).float().to(device)

    opt = torch.optim.AdamW(gen.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val = float("inf")
    best_state = None
    for ep in range(epochs):
        # Anneal STE temperature smoothly from 1.5 down to 0.3
        temp = max(0.3, 1.5 * (0.3 / 1.5) ** (ep / max(epochs - 1, 1)))
        gen.train()
        for (by,) in dl:
            by = by.to(device)
            opt.zero_grad()
            logits = gen(by)
            s_bin = straight_through_binarize(logits, temp=temp)
            pred_spec = surrogate(s_bin)
            loss = F.mse_loss(pred_spec, by)
            loss.backward()
            opt.step()
        sched.step()

        gen.eval()
        with torch.no_grad():
            s_val = (torch.sigmoid(gen(y_v)) >= 0.5).float()
            val_loss = float(F.mse_loss(surrogate(s_val), y_v).item())
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in gen.state_dict().items()}

    if best_state is not None:
        gen.load_state_dict(best_state)
    gen.eval()
    return gen


@torch.no_grad()
def surrogate_ga_inverse_batch(
    surrogate: nn.Module,
    target_specs: np.ndarray,
    seq_len: int,
    device: torch.device,
    pop_size: int = 128,
    n_gens: int = 40,
    mut_rate: float = 0.08,
    seed: int = 123,
    init_structures: np.ndarray | None = None,
) -> Tuple[np.ndarray, float]:
    """Vectorized GPU/CPU Surrogate-assisted Genetic Algorithm for batch inverse design.

    Can optionally be warm-started by Tandem Network outputs (hybrid Tandem+GA)
    or started from random binary populations (pure Surrogate-GA).
    """
    surrogate.eval()
    rng = np.random.default_rng(seed)
    B = target_specs.shape[0]
    t_spec = torch.from_numpy(target_specs).float().to(device)  # (B, F)

    # Initialize population: (B, P, M)
    pop = rng.integers(0, 2, size=(B, pop_size, seq_len)).astype(np.float32)
    if init_structures is not None:
        pop[:, 0, :] = init_structures
        # Add mutated copies of init_structures
        for k in range(1, min(16, pop_size)):
            flip = rng.random((B, seq_len)) < 0.1
            pop[:, k, :] = np.abs(init_structures - flip.astype(np.float32))

    pop_t = torch.from_numpy(pop).to(device)
    t0 = time.perf_counter()

    elite_k = max(8, pop_size // 8)
    for _ in range(n_gens):
        flat = pop_t.reshape(B * pop_size, seq_len)
        preds = surrogate(flat).reshape(B, pop_size, -1)
        mse = ((preds - t_spec[:, None, :]) ** 2).mean(dim=-1)  # (B, P)

        # Select elites
        order = torch.argsort(mse, dim=1)
        elites = torch.gather(
            pop_t, 1, order[:, :elite_k, None].expand(B, elite_k, seq_len)
        )

        # Tournament / elite crossover to fill remaining population
        n_off = pop_size - elite_k
        p1_idx = torch.randint(0, elite_k, (B, n_off), device=device)
        p2_idx = torch.randint(0, elite_k, (B, n_off), device=device)
        p1 = torch.gather(elites, 1, p1_idx[:, :, None].expand(B, n_off, seq_len))
        p2 = torch.gather(elites, 1, p2_idx[:, :, None].expand(B, n_off, seq_len))

        cross_mask = (torch.rand((B, n_off, seq_len), device=device) < 0.5).float()
        children = p1 * cross_mask + p2 * (1.0 - cross_mask)
        mut_mask = (torch.rand((B, n_off, seq_len), device=device) < mut_rate).float()
        children = torch.abs(children - mut_mask)

        pop_t = torch.cat([elites, children], dim=1)

    # Final evaluation to pick best per target
    flat = pop_t.reshape(B * pop_size, seq_len)
    preds = surrogate(flat).reshape(B, pop_size, -1)
    mse = ((preds - t_spec[:, None, :]) ** 2).mean(dim=-1)
    best_idx = torch.argmin(mse, dim=1)
    best_struct = torch.gather(
        pop_t, 1, best_idx[:, None, None].expand(B, 1, seq_len)
    ).squeeze(1)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return best_struct.cpu().numpy().astype(np.int8), elapsed


@torch.no_grad()
def design_custom_bandgap_targets(
    surrogate: nn.Module,
    freqs_khz: np.ndarray,
    seq_len: int,
    device: torch.device,
    lattice_a: float = 0.02,
) -> List[dict]:
    """Design unit cells for 3 custom engineering bandgap targets using Surrogate-GA.

    Objective maximizes average attenuation inside target frequency interval(s)
    while keeping passband attenuation low outside the target interval(s).
    """
    cases = [
        {
            "name": "Case 1: 低频宽带隙 [50, 95] kHz",
            "short_name": "low_freq",
            "intervals": [(50.0, 95.0)],
        },
        {
            "name": "Case 2: 高频带隙 [135, 185] kHz",
            "short_name": "high_freq",
            "intervals": [(135.0, 185.0)],
        },
        {
            "name": "Case 3: 双带隙 [50, 85] & [150, 185] kHz",
            "short_name": "dual_band",
            "intervals": [(50.0, 85.0), (150.0, 185.0)],
        },
    ]

    freqs_hz = freqs_khz * 1e3
    dense_freqs_hz = np.linspace(1e3, 250e3, 2000)
    rng = np.random.default_rng(2026)
    pop_size = 512
    n_gens = 60
    results = []

    for case in cases:
        in_target = np.zeros_like(freqs_khz, dtype=bool)
        for lo, hi in case["intervals"]:
            in_target |= (freqs_khz >= lo) & (freqs_khz <= hi)
        target_mask = torch.from_numpy(in_target.astype(np.float32)).to(device)
        out_mask = 1.0 - target_mask

        pop_t = torch.from_numpy(
            rng.integers(0, 2, size=(pop_size, seq_len)).astype(np.float32)
        ).to(device)

        t0 = time.perf_counter()
        elite_k = 64
        for _ in range(n_gens):
            preds = surrogate(pop_t)  # (P, F)
            # Reward strong attenuation inside target band (capped at 1.2 so all frequencies get covered)
            # and penalize undesired stopbands outside target band
            in_cov = torch.clamp(preds, max=1.2) * target_mask[None, :]
            min_in = (preds[:, in_target]).min(dim=1).values
            out_pen = (preds * out_mask[None, :]).mean(dim=1)
            score = (
                in_cov.sum(dim=1) / target_mask.sum()
                + 0.8 * torch.clamp(min_in, max=0.8)
                - 0.35 * out_pen
            )
            order = torch.argsort(score, descending=True)
            elites = pop_t[order[:elite_k]]
            n_off = pop_size - elite_k
            p1 = elites[torch.randint(0, elite_k, (n_off,), device=device)]
            p2 = elites[torch.randint(0, elite_k, (n_off,), device=device)]
            cm = (torch.rand((n_off, seq_len), device=device) < 0.5).float()
            ch = p1 * cm + p2 * (1.0 - cm)
            mm = (torch.rand((n_off, seq_len), device=device) < 0.08).float()
            ch = torch.abs(ch - mm)
            pop_t = torch.cat([elites, ch], dim=0)

        preds = surrogate(pop_t)
        in_cov = torch.clamp(preds, max=1.2) * target_mask[None, :]
        min_in = (preds[:, in_target]).min(dim=1).values
        out_pen = (preds * out_mask[None, :]).mean(dim=1)
        score = (
            in_cov.sum(dim=1) / target_mask.sum()
            + 0.8 * torch.clamp(min_in, max=0.8)
            - 0.35 * out_pen
        )
        best_s = pop_t[torch.argmax(score)].cpu().numpy().astype(np.int8)
        design_ms = (time.perf_counter() - t0) * 1e3

        # Exact TMM physical verification
        ht_dense = compute_half_trace_batch(
            best_s[None, :], dense_freqs_hz, lattice_a=lattice_a
        )[0]
        k_re, k_im = compute_bloch_dispersion(best_s, dense_freqs_hz, lattice_a=lattice_a)
        _, t_db_10 = compute_transmission_spectrum(
            best_s, dense_freqs_hz, n_cells=10, lattice_a=lattice_a
        )
        exact_gaps = extract_bandgaps(ht_dense, dense_freqs_hz)

        # Coverage ratio inside target intervals
        dense_f_khz = dense_freqs_hz / 1e3
        dense_in = np.zeros_like(dense_f_khz, dtype=bool)
        for lo, hi in case["intervals"]:
            dense_in |= (dense_f_khz >= lo) & (dense_f_khz <= hi)
        is_gap_dense = np.abs(ht_dense) > 1.0
        coverage_pct = float(np.mean(is_gap_dense[dense_in]) * 100.0)
        mean_db_in = float(np.mean(t_db_10[dense_in]))

        results.append(
            {
                "name": case["name"],
                "short_name": case["short_name"],
                "intervals_khz": case["intervals"],
                "structure": best_s.tolist(),
                "steel_fraction": float(np.mean(best_s)),
                "design_time_ms": design_ms,
                "target_coverage_pct": coverage_pct,
                "mean_transmission_db_n10": mean_db_in,
                "exact_bandgaps_khz": [[lo / 1e3, hi / 1e3] for lo, hi in exact_gaps],
                "dense_freqs_khz": dense_f_khz,
                "k_re_norm": k_re,
                "k_im_a": k_im,
                "t_db_10": t_db_10,
            }
        )
    return results


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    data_path = Path("results/data/dataset_m20.npz")
    out_dir = Path("results/ai")
    out_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(data_path)
    structures = d["structures"]
    attenuation = d["attenuation"]
    freqs_khz = d["freqs_khz"]
    idx_train, idx_val, idx_test = d["idx_train"], d["idx_val"], d["idx_test"]

    x_tr, y_tr = structures[idx_train], attenuation[idx_train]
    x_va, y_va = structures[idx_val], attenuation[idx_val]
    x_te, y_te = structures[idx_test], attenuation[idx_test]
    M = structures.shape[1]
    F_dim = attenuation.shape[1]

    # Benchmark TMM runtime on 1,000 test structures for speedup comparison
    freqs_hz = freqs_khz.astype(np.float64) * 1e3
    t0 = time.perf_counter()
    _ = compute_half_trace_batch(x_te[:1000], freqs_hz, lattice_a=0.02)
    tmm_ms_per_1k = (time.perf_counter() - t0) * 1e3
    print(f"Exact vectorized TMM runtime: {tmm_ms_per_1k:.2f} ms / 1000 structures")

    # 1. Forward Surrogate Architecture Ablation
    model_specs = {
        "MLP": ForwardMLP(seq_len=M, out_dim=F_dim, hidden=256),
        "CNN-Zero": ForwardCNN1D(out_dim=F_dim, channels=96, padding_mode="zeros", dihedral_sym=False),
        "CNN-Circular": ForwardCNN1D(out_dim=F_dim, channels=96, padding_mode="circular", dihedral_sym=False),
        "CNN-Dihedral": ForwardCNN1D(out_dim=F_dim, channels=96, padding_mode="circular", dihedral_sym=True),
    }

    forward_results: Dict[str, dict] = {}
    forward_preds: Dict[str, np.ndarray] = {}
    trained_models: Dict[str, nn.Module] = {}

    for name, model in model_specs.items():
        print(f"\n--- Training Forward Model: {name} ---")
        set_seed(42)
        m, hist, tr_time = train_forward_model(
            model, x_tr, y_tr, x_va, y_va, device=device, epochs=90, batch_size=256, lr=2e-3
        )
        preds, metrics, infer_ms = eval_forward_model(m, x_te, y_te, device=device)
        metrics["train_time_sec"] = tr_time
        metrics["speedup_vs_tmm"] = tmm_ms_per_1k / max(infer_ms, 1e-6)
        forward_results[name] = metrics
        forward_preds[name] = preds
        trained_models[name] = m
        print(
            f"  {name:14s}: R2={metrics['r2']:.4f}, MAE={metrics['mae']:.4f}, "
            f"IoU={metrics['bandgap_iou']:.4f}, ShiftMAE={metrics['cyclic_shift_mae']:.2e}, "
            f"Speedup={metrics['speedup_vs_tmm']:.1f}x"
        )

    best_surrogate = trained_models["CNN-Dihedral"]
    torch.save(best_surrogate.state_dict(), out_dir / "cnn_dihedral.pt")

    # 2. Data-size sensitivity ablation (CNN-Dihedral vs MLP at 10%, 25%, 50%, 100% train data)
    print("\n--- Data-size Sensitivity Ablation ---")
    size_ablation = []
    for frac in (0.1, 0.25, 0.5, 1.0):
        n_sub = int(len(x_tr) * frac)
        row = {"fraction": frac, "n_train": n_sub}
        for name, factory in [
            ("MLP", lambda: ForwardMLP(seq_len=M, out_dim=F_dim, hidden=256)),
            ("CNN-Dihedral", lambda: ForwardCNN1D(out_dim=F_dim, channels=96, padding_mode="circular", dihedral_sym=True)),
        ]:
            set_seed(42)
            m_sub, _, _ = train_forward_model(
                factory(), x_tr[:n_sub], y_tr[:n_sub], x_va, y_va, device=device, epochs=80, batch_size=128
            )
            _, met, _ = eval_forward_model(m_sub, x_te, y_te, device=device)
            row[f"{name}_r2"] = met["r2"]
            row[f"{name}_mae"] = met["mae"]
            row[f"{name}_iou"] = met["bandgap_iou"]
        size_ablation.append(row)
        print(
            f"  n={n_sub:4d}: MLP R2={row['MLP_r2']:.4f} vs CNN-Dihedral R2={row['CNN-Dihedral_r2']:.4f}"
        )

    # 3. Inverse Design Comparison on 200 held-out test spectra (exact TMM verification!)
    print("\n--- Training & Evaluating Inverse Design Methods ---")
    n_inv_test = 200
    y_inv_te = y_te[:n_inv_test]

    # 3a. Direct Inverse NN
    set_seed(42)
    direct_gen = train_direct_inverse(x_tr, y_tr, device=device, epochs=90)
    t0 = time.perf_counter()
    with torch.no_grad():
        s_direct = (
            torch.sigmoid(direct_gen(torch.from_numpy(y_inv_te).float().to(device))) >= 0.5
        ).cpu().numpy().astype(np.int8)
    direct_time_ms = (time.perf_counter() - t0) * 1e3 / n_inv_test
    ht_direct = compute_half_trace_batch(s_direct, freqs_hz, lattice_a=0.02)
    spec_direct = np.arccosh(np.maximum(np.abs(ht_direct), 1.0)).astype(np.float32)
    met_direct = spectrum_metrics(y_inv_te, spec_direct)
    met_direct["design_ms_per_target"] = direct_time_ms

    # 3b. Tandem Network (STE)
    set_seed(42)
    tandem_gen = train_tandem_inverse(
        best_surrogate, y_tr, y_va, seq_len=M, device=device, epochs=120
    )
    t0 = time.perf_counter()
    with torch.no_grad():
        s_tandem = (
            torch.sigmoid(tandem_gen(torch.from_numpy(y_inv_te).float().to(device))) >= 0.5
        ).cpu().numpy().astype(np.int8)
    tandem_time_ms = (time.perf_counter() - t0) * 1e3 / n_inv_test
    ht_tandem = compute_half_trace_batch(s_tandem, freqs_hz, lattice_a=0.02)
    spec_tandem = np.arccosh(np.maximum(np.abs(ht_tandem), 1.0)).astype(np.float32)
    met_tandem = spectrum_metrics(y_inv_te, spec_tandem)
    met_tandem["design_ms_per_target"] = tandem_time_ms

    # 3c. Surrogate-GA (from random init)
    s_ga, ga_total_s = surrogate_ga_inverse_batch(
        best_surrogate, y_inv_te, seq_len=M, device=device, pop_size=128, n_gens=45
    )
    ht_ga = compute_half_trace_batch(s_ga, freqs_hz, lattice_a=0.02)
    spec_ga = np.arccosh(np.maximum(np.abs(ht_ga), 1.0)).astype(np.float32)
    met_ga = spectrum_metrics(y_inv_te, spec_ga)
    met_ga["design_ms_per_target"] = ga_total_s * 1e3 / n_inv_test

    # 3d. Hybrid Tandem + Surrogate-GA (warm-started)
    s_hyb, hyb_total_s = surrogate_ga_inverse_batch(
        best_surrogate,
        y_inv_te,
        seq_len=M,
        device=device,
        pop_size=128,
        n_gens=30,
        init_structures=s_tandem.astype(np.float32),
    )
    ht_hyb = compute_half_trace_batch(s_hyb, freqs_hz, lattice_a=0.02)
    spec_hyb = np.arccosh(np.maximum(np.abs(ht_hyb), 1.0)).astype(np.float32)
    met_hyb = spectrum_metrics(y_inv_te, spec_hyb)
    met_hyb["design_ms_per_target"] = tandem_time_ms + hyb_total_s * 1e3 / n_inv_test

    inverse_results = {
        "Direct-Inverse": met_direct,
        "Tandem-STE": met_tandem,
        "Surrogate-GA": met_ga,
        "Tandem+GA": met_hyb,
    }
    for k, v in inverse_results.items():
        print(
            f"  {k:15s}: Exact-TMM R2={v['r2']:.4f}, MAE={v['mae']:.4f}, "
            f"IoU={v['bandgap_iou']:.4f}, time={v['design_ms_per_target']:.2f} ms/target"
        )

    # 4. Custom Engineering Bandgap Target Inverse Design Cases
    print("\n--- Custom Engineering Bandgap Inverse Design ---")
    custom_cases = design_custom_bandgap_targets(
        best_surrogate, freqs_khz, seq_len=M, device=device, lattice_a=0.02
    )
    custom_summary = []
    custom_arrays = {}
    for c in custom_cases:
        print(
            f"  {c['name']}: coverage={c['target_coverage_pct']:.1f}%, "
            f"mean T(N=10)={c['mean_transmission_db_n10']:.1f} dB, "
            f"time={c['design_time_ms']:.1f} ms"
        )
        sn = c["short_name"]
        custom_arrays[f"{sn}_freqs_khz"] = c["dense_freqs_khz"]
        custom_arrays[f"{sn}_k_re"] = c["k_re_norm"]
        custom_arrays[f"{sn}_k_im"] = c["k_im_a"]
        custom_arrays[f"{sn}_t_db_10"] = c["t_db_10"]
        custom_arrays[f"{sn}_struct"] = np.array(c["structure"], dtype=np.int8)
        custom_summary.append(
            {
                k: v
                for k, v in c.items()
                if k not in ("dense_freqs_khz", "k_re_norm", "k_im_a", "t_db_10")
            }
        )

    # Save all outputs
    summary = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "tmm_ms_per_1k": tmm_ms_per_1k,
        "forward_ablation": forward_results,
        "size_ablation": size_ablation,
        "inverse_comparison": inverse_results,
        "custom_cases": custom_summary,
    }
    with open(out_dir / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    np.savez_compressed(
        out_dir / "eval_arrays.npz",
        freqs_khz=freqs_khz,
        y_te=y_te,
        pred_mlp=forward_preds["MLP"],
        pred_cnn_zero=forward_preds["CNN-Zero"],
        pred_cnn_circ=forward_preds["CNN-Circular"],
        pred_cnn_dih=forward_preds["CNN-Dihedral"],
        y_inv_te=y_inv_te,
        spec_direct=spec_direct,
        spec_tandem=spec_tandem,
        spec_ga=spec_ga,
        spec_hyb=spec_hyb,
        **custom_arrays,
    )
    print(f"\nAll results saved to {out_dir}")


if __name__ == "__main__":
    main()
