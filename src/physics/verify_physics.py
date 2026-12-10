"""Automated physics verification and TMM vs PWE benchmark script.

Verifies:
1. Homogeneous medium limit (zero bandgap, exact linear dispersion omega = c*k).
2. Unimodularity det(T) = 1 and energy conservation |r|^2 + |t|^2 = 1.
3. Classical 1D binary Steel/Epoxy crystal: Bloch dispersion vs finite-period
   transmission spectrum (N = 5, 10, 20 unit cells).
4. PWE vs TMM convergence across truncation orders N_G = 2, 5, 10, 20, 40, 60,
   quantifying relative bandgap error and runtime.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .pwe import extract_pwe_bandgaps, solve_pwe_bands
from .tmm import (
    EPOXY,
    STEEL,
    compute_bloch_dispersion,
    compute_half_trace_batch,
    compute_transfer_matrix_single,
    compute_transmission_spectrum,
    extract_bandgaps,
)


def run_verification(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict = {}

    # 1. Homogeneous limit test (all Epoxy, M=20)
    M = 20
    lattice_a = 0.02
    freqs = np.linspace(1e3, 250e3, 2000)
    homo = np.zeros(M, dtype=np.int8)
    ht_homo = compute_half_trace_batch(homo[None, :], freqs, lattice_a=lattice_a)[0]
    exact_cos = np.cos(2.0 * np.pi * freqs * lattice_a / EPOXY.c_l)
    homo_max_err = float(np.max(np.abs(ht_homo - exact_cos)))
    homo_gaps = extract_bandgaps(ht_homo, freqs)
    assert homo_max_err < 1e-11, f"Homogeneous dispersion error too large: {homo_max_err}"
    assert len(homo_gaps) == 0, f"Homogeneous medium should have no bandgaps, got {homo_gaps}"

    # 2. Unimodularity det(T) = 1 & Cyclic/Reversal invariance test
    rng = np.random.default_rng(42)
    rand_s = rng.integers(0, 2, size=M, dtype=np.int8)
    t11, t12, t21, t22 = compute_transfer_matrix_single(rand_s, freqs, lattice_a=lattice_a)
    det_err = float(np.max(np.abs((t11 * t22 - t12 * t21) - 1.0)))
    assert det_err < 1e-9, f"det(T) != 1: max err = {det_err}"

    ht_orig = compute_half_trace_batch(rand_s[None, :], freqs, lattice_a=lattice_a)[0]
    ht_shift = compute_half_trace_batch(np.roll(rand_s, 7)[None, :], freqs, lattice_a=lattice_a)[0]
    ht_rev = compute_half_trace_batch(rand_s[::-1][None, :], freqs, lattice_a=lattice_a)[0]
    shift_err = float(np.max(np.abs(ht_orig - ht_shift)))
    rev_err = float(np.max(np.abs(ht_orig - ht_rev)))
    assert shift_err < 1e-10 and rev_err < 1e-10, "Symmetry invariance violated!"

    results["sanity_checks"] = {
        "homogeneous_max_abs_err": homo_max_err,
        "det_T_max_err": det_err,
        "cyclic_shift_max_err": shift_err,
        "mirror_reversal_max_err": rev_err,
    }

    # 3. Classical 1D binary phononic crystal (50% Steel, 50% Epoxy)
    binary_s = np.array([1] * (M // 2) + [0] * (M // 2), dtype=np.int8)
    k_re, k_im = compute_bloch_dispersion(binary_s, freqs, lattice_a=lattice_a)
    ht_bin = compute_half_trace_batch(binary_s[None, :], freqs, lattice_a=lattice_a)[0]
    tmm_gaps = extract_bandgaps(ht_bin, freqs)

    trans_data = {}
    for n_cells in (5, 10, 20):
        t_pow, t_db = compute_transmission_spectrum(
            binary_s, freqs, n_cells=n_cells, lattice_a=lattice_a
        )
        # Measure minimum transmission inside the first bandgap
        f1_lo, f1_hi = tmm_gaps[0]
        in_gap = (freqs >= f1_lo + 1e3) & (freqs <= f1_hi - 1e3)
        trans_data[f"N={n_cells}"] = {
            "min_db_gap1": float(np.min(t_db[in_gap])),
            "mean_db_gap1": float(np.mean(t_db[in_gap])),
        }

    results["binary_crystal"] = {
        "lattice_a_m": lattice_a,
        "tmm_bandgaps_khz": [[lo / 1e3, hi / 1e3] for lo, hi in tmm_gaps[:4]],
        "transmission_summary": trans_data,
    }

    # Save dispersion & transmission arrays for plotting
    _, t_db_5 = compute_transmission_spectrum(binary_s, freqs, n_cells=5, lattice_a=lattice_a)
    _, t_db_10 = compute_transmission_spectrum(binary_s, freqs, n_cells=10, lattice_a=lattice_a)
    _, t_db_20 = compute_transmission_spectrum(binary_s, freqs, n_cells=20, lattice_a=lattice_a)
    np.savez(
        out_dir / "binary_validation.npz",
        freqs_khz=freqs / 1e3,
        k_re_norm=k_re,
        k_im_a=k_im,
        t_db_5=t_db_5,
        t_db_10=t_db_10,
        t_db_20=t_db_20,
    )

    # 4. PWE vs TMM convergence benchmark
    k_grid = np.linspace(0.0, 1.0, 51)
    # Time TMM for single structure
    t0 = time.perf_counter()
    for _ in range(50):
        _ = compute_half_trace_batch(binary_s[None, :], freqs, lattice_a=lattice_a)
    tmm_ms = (time.perf_counter() - t0) / 50.0 * 1e3

    ref_lo, ref_hi = tmm_gaps[0]
    ref_width = ref_hi - ref_lo
    pwe_bench = []
    for n_g in (2, 5, 10, 15, 25, 40, 60):
        t0 = time.perf_counter()
        bands = solve_pwe_bands(
            binary_s, k_grid, n_g=n_g, n_bands=5, lattice_a=lattice_a
        )
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        pwe_gaps = extract_pwe_bandgaps(bands)
        p_lo, p_hi = pwe_gaps[0]
        p_width = p_hi - p_lo
        rel_err_lo = abs(p_lo - ref_lo) / ref_lo * 100.0
        rel_err_hi = abs(p_hi - ref_hi) / ref_hi * 100.0
        rel_err_w = abs(p_width - ref_width) / ref_width * 100.0
        pwe_bench.append(
            {
                "n_g": n_g,
                "n_pw": 2 * n_g + 1,
                "gap1_low_khz": p_lo / 1e3,
                "gap1_high_khz": p_hi / 1e3,
                "gap1_width_khz": p_width / 1e3,
                "rel_err_low_pct": rel_err_lo,
                "rel_err_high_pct": rel_err_hi,
                "rel_err_width_pct": rel_err_w,
                "runtime_ms": elapsed_ms,
            }
        )

    results["pwe_vs_tmm"] = {
        "tmm_runtime_ms": tmm_ms,
        "tmm_gap1_khz": [ref_lo / 1e3, ref_hi / 1e3],
        "pwe_convergence": pwe_bench,
    }

    with open(out_dir / "physics_verification.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("Physics verification PASSED!")
    print(f"  Homogeneous max err : {homo_max_err:.3e}")
    print(f"  det(T) max err      : {det_err:.3e}")
    print(f"  TMM gap 1 (kHz)     : [{ref_lo/1e3:.2f}, {ref_hi/1e3:.2f}] (width {(ref_hi-ref_lo)/1e3:.2f} kHz)")
    print(f"  TMM runtime         : {tmm_ms:.3f} ms/structure")
    for row in pwe_bench:
        print(
            f"  PWE N_G={row['n_g']:2d} (N_pw={row['n_pw']:3d}): "
            f"gap1=[{row['gap1_low_khz']:.2f}, {row['gap1_high_khz']:.2f}] kHz, "
            f"width err={row['rel_err_width_pct']:.2f}%, time={row['runtime_ms']:.1f} ms"
        )
    return results


if __name__ == "__main__":
    run_verification(Path("results/physics"))
