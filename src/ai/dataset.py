"""Dataset generation with dihedral-symmetry canonical deduplication.

Because the 1D TMM trace Tr(T(omega)) is strictly invariant under cyclic shifts
(Bloch translational symmetry) and spatial reversal (reciprocity), up to 2*M
binary encodings correspond to the exact same physical crystal.

We canonicalize each M=20 binary unit cell to its lexicographically smallest
representative in its dihedral orbit D_M, guaranteeing ZERO symmetry data
leakage between training, validation, and test splits.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from src.physics.tmm import (
    compute_half_trace_batch,
    summarize_bandgap_features,
)


def dihedral_canonical(bits: Tuple[int, ...]) -> Tuple[int, ...]:
    """Return lexicographically smallest representative under cyclic shift + reversal."""
    M = len(bits)
    rev = bits[::-1]
    best = bits
    for k in range(M):
        cand1 = bits[k:] + bits[:k]
        if cand1 < best:
            best = cand1
        cand2 = rev[k:] + rev[:k]
        if cand2 < best:
            best = cand2
    return best


def sample_unique_crystals(
    n_samples: int = 12000,
    M: int = 20,
    seed: int = 42,
) -> np.ndarray:
    """Sample n_samples physically distinct (dihedral-unique) M-sublayer unit cells.

    Mixes stratified random sampling across filling fractions (1..M-1) with
    block-structured (low-interface-count) unit cells so classical binary/ternary
    and complex multi-layer structures are all well represented.
    """
    rng = np.random.default_rng(seed)
    seen: set[Tuple[int, ...]] = set()
    structures = []

    # 1. Add all classical 2-block binary crystals (filling fractions 1..M-1)
    for k in range(1, M):
        bits = tuple([1] * k + [0] * (M - k))
        canon = dihedral_canonical(bits)
        if canon not in seen:
            seen.add(canon)
            structures.append(canon)

    # 2. Add random 4-block and 6-block structured crystals (~15% of dataset)
    target_structured = int(n_samples * 0.15)
    attempts = 0
    while len(structures) < target_structured and attempts < target_structured * 20:
        attempts += 1
        n_blocks = int(rng.choice([4, 6]))
        cuts = np.sort(rng.choice(np.arange(1, M), size=n_blocks - 1, replace=False))
        arr = np.zeros(M, dtype=np.int8)
        start_val = int(rng.integers(0, 2))
        prev = 0
        for idx, c in enumerate(list(cuts) + [M]):
            arr[prev:c] = (start_val + idx) % 2
            prev = c
        if 0 < arr.sum() < M:
            canon = dihedral_canonical(tuple(int(x) for x in arr))
            if canon not in seen:
                seen.add(canon)
                structures.append(canon)

    # 3. Fill remaining with uniform random binary strings across filling ratios
    while len(structures) < n_samples:
        # Pick filling count uniformly from 2..M-2 for rich bandgap diversity
        k = int(rng.integers(2, M - 1))
        arr = np.zeros(M, dtype=np.int8)
        arr[rng.choice(M, size=k, replace=False)] = 1
        canon = dihedral_canonical(tuple(int(x) for x in arr))
        if canon not in seen:
            seen.add(canon)
            structures.append(canon)

    # Randomly apply a cyclic shift to each canonical structure so the model
    # does not overfit to canonical-form lexicographical alignment!
    out = np.array(structures, dtype=np.int8)
    for i in range(len(out)):
        shift = int(rng.integers(0, M))
        out[i] = np.roll(out[i], shift)
        if rng.random() < 0.5:
            out[i] = out[i, ::-1]
    return out


def generate_dataset(
    out_dir: Path,
    n_samples: int = 12000,
    M: int = 20,
    n_freqs: int = 128,
    f_min_khz: float = 1.0,
    f_max_khz: float = 250.0,
    lattice_a: float = 0.02,
    seed: int = 42,
) -> Dict[str, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    structures = sample_unique_crystals(n_samples=n_samples, M=M, seed=seed)
    freqs_hz = np.linspace(f_min_khz * 1e3, f_max_khz * 1e3, n_freqs)

    # Compute exact TMM attenuation spectrum alpha(f)*a = arccosh(max(|0.5*Tr(T)|, 1))
    batch_size = 1000
    attenuation = np.zeros((n_samples, n_freqs), dtype=np.float32)
    half_traces = np.zeros((n_samples, n_freqs), dtype=np.float32)
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        ht = compute_half_trace_batch(
            structures[start:end], freqs_hz, lattice_a=lattice_a
        )
        half_traces[start:end] = ht.astype(np.float32)
        attenuation[start:end] = np.arccosh(np.maximum(np.abs(ht), 1.0)).astype(
            np.float32
        )

    # Compute summary bandgap statistics for dataset analysis
    gap_ratios = np.zeros(n_samples, dtype=np.float32)
    widest_widths = np.zeros(n_samples, dtype=np.float32)
    widest_centers = np.zeros(n_samples, dtype=np.float32)
    num_gaps = np.zeros(n_samples, dtype=np.float32)
    for i in range(n_samples):
        info = summarize_bandgap_features(half_traces[i], freqs_hz)
        gap_ratios[i] = info["total_gap_ratio"]
        widest_widths[i] = info["widest_width_khz"]
        widest_centers[i] = 0.5 * (info["widest_low_khz"] + info["widest_high_khz"])
        num_gaps[i] = info["num_gaps"]

    # Deterministic 80/10/10 split (canonical deduplication guarantees zero leakage)
    rng = np.random.default_rng(seed + 1)
    perm = rng.permutation(n_samples)
    n_train = int(n_samples * 0.8)
    n_val = int(n_samples * 0.1)
    idx_train = perm[:n_train]
    idx_val = perm[n_train : n_train + n_val]
    idx_test = perm[n_train + n_val :]

    np.savez_compressed(
        out_dir / "dataset_m20.npz",
        structures=structures,
        attenuation=attenuation,
        freqs_khz=(freqs_hz / 1e3).astype(np.float32),
        gap_ratios=gap_ratios,
        widest_widths=widest_widths,
        widest_centers=widest_centers,
        num_gaps=num_gaps,
        idx_train=idx_train,
        idx_val=idx_val,
        idx_test=idx_test,
    )

    elapsed = time.perf_counter() - t0
    meta = {
        "n_samples": n_samples,
        "M": M,
        "n_freqs": n_freqs,
        "f_min_khz": f_min_khz,
        "f_max_khz": f_max_khz,
        "lattice_a_m": lattice_a,
        "n_train": int(len(idx_train)),
        "n_val": int(len(idx_val)),
        "n_test": int(len(idx_test)),
        "mean_gap_ratio": float(np.mean(gap_ratios)),
        "max_gap_ratio": float(np.max(gap_ratios)),
        "mean_widest_width_khz": float(np.mean(widest_widths)),
        "max_widest_width_khz": float(np.max(widest_widths)),
        "mean_attenuation": float(np.mean(attenuation)),
        "max_attenuation": float(np.max(attenuation)),
        "generation_time_sec": elapsed,
    }
    with open(out_dir / "dataset_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(
        f"Generated {n_samples} unique M={M} crystals in {elapsed:.2f}s "
        f"(mean gap ratio={meta['mean_gap_ratio']:.3f}, max={meta['max_gap_ratio']:.3f})"
    )
    return meta


if __name__ == "__main__":
    generate_dataset(Path("results/data"))
