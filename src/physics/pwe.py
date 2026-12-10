"""1D Multi-layer Phononic Crystal Plane Wave Expansion (PWE) solver.

Solves the generalized Hermitian eigenvalue problem
    K(k) u = omega^2 M u
for 1D piecewise-constant periodic elastic media, used to cross-validate
the exact Transfer Matrix Method (TMM) and quantify PWE truncation error.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .tmm import EPOXY, STEEL, Material


def fourier_coefficients_piecewise(
    values: np.ndarray, max_m: int
) -> np.ndarray:
    """Exact analytical Fourier coefficients f_m of a piecewise-constant periodic function.

    The unit cell [0, a) is divided into M equal sublayers with values[j] on
    [j*a/M, (j+1)*a/M). Returns coefficients for m in [-max_m, ..., +max_m].
    """
    M = len(values)
    ms = np.arange(-max_m, max_m + 1, dtype=np.int64)
    coeffs = np.zeros(len(ms), dtype=np.complex128)
    j = np.arange(M, dtype=np.float64)

    for idx, m in enumerate(ms):
        if m == 0:
            coeffs[idx] = np.mean(values)
        else:
            # (1/a) int_{j*a/M}^{(j+1)*a/M} exp(-i 2*pi*m*x/a) dx
            # = (1 / (-i 2*pi*m)) * (exp(-i 2*pi*m*(j+1)/M) - exp(-i 2*pi*m*j/M))
            phase0 = np.exp(-1j * 2.0 * np.pi * m * j / M)
            phase1 = np.exp(-1j * 2.0 * np.pi * m * (j + 1.0) / M)
            integral = (phase1 - phase0) / (-1j * 2.0 * np.pi * m)
            coeffs[idx] = np.sum(values * integral)
    return coeffs


def solve_pwe_bands(
    structure: np.ndarray,
    k_norm_grid: np.ndarray,
    n_g: int = 15,
    n_bands: int = 6,
    lattice_a: float = 0.02,
    mat0: Material = EPOXY,
    mat1: Material = STEEL,
) -> np.ndarray:
    """Compute dispersion bands f(k) in Hz via Plane Wave Expansion.

    Args:
        structure: Binary array of length M.
        k_norm_grid: Normalized Bloch wavenumber k * a / pi in [0, 1].
        n_g: Truncation order; total plane waves N_pw = 2 * n_g + 1.
        n_bands: Number of lowest bands to return.
        lattice_a: Lattice constant a in meters.
        mat0, mat1: Constituent materials.

    Returns:
        freqs_hz: Array of shape (len(k_norm_grid), n_bands) in Hz.
    """
    s = np.asarray(structure, dtype=np.int8)
    rho_vals = np.where(s == 0, mat0.rho, mat1.rho)
    c11_vals = np.where(s == 0, mat0.c11, mat1.c11)

    n_pw = 2 * n_g + 1
    max_diff = 2 * n_g
    rho_fc = fourier_coefficients_piecewise(rho_vals, max_diff)
    c11_fc = fourier_coefficients_piecewise(c11_vals, max_diff)

    # Build Toeplitz matrices M_mat[p, q] = rho_{G_p - G_q} and C_mat[p, q] = C_{G_p - G_q}
    idx = np.arange(-n_g, n_g + 1)
    diff = idx[:, None] - idx[None, :] + max_diff  # shift to [0, 4*n_g]
    M_mat = rho_fc[diff]
    C_mat = c11_fc[diff]

    # M_mat is Hermitian positive-definite (rho(x) > 0), so Cholesky reduction
    # K u = omega^2 M u  <=>  (L^-1 K L^-H) y = omega^2 y, where M = L L^H.
    L_chol = np.linalg.cholesky(M_mat)
    L_inv = np.linalg.inv(L_chol)
    L_inv_H = L_inv.conj().T

    G_vec = (2.0 * np.pi / lattice_a) * idx  # (n_pw,)
    freqs_out = np.zeros((len(k_norm_grid), n_bands), dtype=np.float64)

    for ik, kn in enumerate(k_norm_grid):
        k = kn * (np.pi / lattice_a)
        k_plus_G = k + G_vec
        K_mat = (k_plus_G[:, None] * k_plus_G[None, :]) * C_mat
        A_herm = L_inv @ K_mat @ L_inv_H
        A_herm = 0.5 * (A_herm + A_herm.conj().T)
        eigvals = np.linalg.eigvalsh(A_herm)[:n_bands]
        eigvals = np.maximum(eigvals, 0.0)
        freqs_out[ik] = np.sqrt(eigvals) / (2.0 * np.pi)

    return freqs_out


def extract_pwe_bandgaps(bands_hz: np.ndarray) -> list[Tuple[float, float]]:
    """Extract bandgaps between consecutive dispersion bands."""
    gaps: list[Tuple[float, float]] = []
    n_bands = bands_hz.shape[1]
    for b in range(n_bands - 1):
        lo = float(np.max(bands_hz[:, b]))
        hi = float(np.min(bands_hz[:, b + 1]))
        if hi > lo:
            gaps.append((lo, hi))
    return gaps
