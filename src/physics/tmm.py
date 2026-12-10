"""1D Multi-layer Phononic Crystal Transfer Matrix Method (TMM) solver.

Computes exact Floquet-Bloch dispersion relations, bandgap boundaries,
and finite-period transmission spectra for 1D layered elastic media
(longitudinal P-wave or transverse S-wave propagation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class Material:
    name: str
    rho: float  # kg/m^3
    c_l: float  # longitudinal wave speed, m/s

    @property
    def c11(self) -> float:
        return self.rho * (self.c_l ** 2)

    @property
    def impedance(self) -> float:
        return self.rho * self.c_l


# Classic high-contrast phononic crystal constituents (Epoxy / Steel)
EPOXY = Material(name="Epoxy", rho=1180.0, c_l=2540.0)
STEEL = Material(name="Steel", rho=7800.0, c_l=5940.0)


def compute_half_trace_batch(
    structures: np.ndarray,
    freqs_hz: np.ndarray,
    lattice_a: float = 0.02,
    mat0: Material = EPOXY,
    mat1: Material = STEEL,
) -> np.ndarray:
    """Vectorized TMM calculation of 0.5 * Tr(T(omega)) for a batch of structures.

    Args:
        structures: Binary array of shape (B, M) with entries in {0, 1}.
        freqs_hz: 1D frequency grid in Hz of shape (F,), strictly > 0.
        lattice_a: Lattice constant a in meters (default 20 mm).
        mat0: Material for bit 0 (default Epoxy).
        mat1: Material for bit 1 (default Steel).

    Returns:
        half_trace: Array of shape (B, F) equal to cos(k_B * a).
    """
    structures = np.asarray(structures, dtype=np.int8)
    if structures.ndim == 1:
        structures = structures[None, :]
    B, M = structures.shape
    freqs_hz = np.asarray(freqs_hz, dtype=np.float64)
    F = freqs_hz.shape[0]

    h = lattice_a / M
    omega = 2.0 * np.pi * freqs_hz  # (F,)

    # Precompute single-layer transfer matrix entries for mat0 and mat1: shape (2, F)
    c_arr = np.array([mat0.c_l, mat1.c_l], dtype=np.float64)[:, None]
    z_arr = np.array([mat0.impedance, mat1.impedance], dtype=np.float64)[:, None]
    kh = (omega[None, :] / c_arr) * h  # (2, F)
    cos_kh = np.cos(kh)
    sin_kh = np.sin(kh)
    wz = omega[None, :] * z_arr  # (2, F)

    m11_tab = cos_kh
    m12_tab = sin_kh / wz
    m21_tab = -wz * sin_kh
    m22_tab = cos_kh

    # Initialize cumulative transfer matrix T = I for all (B, F)
    t11 = np.ones((B, F), dtype=np.float64)
    t12 = np.zeros((B, F), dtype=np.float64)
    t21 = np.zeros((B, F), dtype=np.float64)
    t22 = np.ones((B, F), dtype=np.float64)

    # T_total = M_M @ ... @ M_1
    for j in range(M):
        idx = structures[:, j]  # (B,)
        a11 = m11_tab[idx]  # (B, F)
        a12 = m12_tab[idx]
        a21 = m21_tab[idx]
        a22 = m22_tab[idx]

        n11 = a11 * t11 + a12 * t21
        n12 = a11 * t12 + a12 * t22
        n21 = a21 * t11 + a22 * t21
        n22 = a21 * t12 + a22 * t22
        t11, t12, t21, t22 = n11, n12, n21, n22

    return 0.5 * (t11 + t22)


def compute_transfer_matrix_single(
    structure: np.ndarray,
    freqs_hz: np.ndarray,
    lattice_a: float = 0.02,
    mat0: Material = EPOXY,
    mat1: Material = STEEL,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute full 2x2 unit-cell transfer matrix entries (t11, t12, t21, t22) for one structure."""
    s = np.asarray(structure, dtype=np.int8)
    M = s.shape[0]
    h = lattice_a / M
    omega = 2.0 * np.pi * np.asarray(freqs_hz, dtype=np.float64)
    F = omega.shape[0]

    c_arr = np.array([mat0.c_l, mat1.c_l], dtype=np.float64)
    z_arr = np.array([mat0.impedance, mat1.impedance], dtype=np.float64)

    t11 = np.ones(F, dtype=np.float64)
    t12 = np.zeros(F, dtype=np.float64)
    t21 = np.zeros(F, dtype=np.float64)
    t22 = np.ones(F, dtype=np.float64)

    for j in range(M):
        m_id = int(s[j])
        kh = (omega / c_arr[m_id]) * h
        cos_kh = np.cos(kh)
        sin_kh = np.sin(kh)
        wz = omega * z_arr[m_id]

        a11, a12, a21, a22 = cos_kh, sin_kh / wz, -wz * sin_kh, cos_kh
        n11 = a11 * t11 + a12 * t21
        n12 = a11 * t12 + a12 * t22
        n21 = a21 * t11 + a22 * t21
        n22 = a21 * t12 + a22 * t22
        t11, t12, t21, t22 = n11, n12, n21, n22

    return t11, t12, t21, t22


def compute_transmission_spectrum(
    structure: np.ndarray,
    freqs_hz: np.ndarray,
    n_cells: int = 10,
    lattice_a: float = 0.02,
    mat0: Material = EPOXY,
    mat1: Material = STEEL,
    host_mat: Material = EPOXY,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute power transmission |t|^2 (and in dB) for N unit cells in a host medium.

    Uses matrix exponentiation by squaring on the 2x2 unit-cell transfer matrix.
    """
    t11, t12, t21, t22 = compute_transfer_matrix_single(
        structure, freqs_hz, lattice_a=lattice_a, mat0=mat0, mat1=mat1
    )

    # Raise 2x2 matrix to power n_cells via binary exponentiation
    r11 = np.ones_like(t11)
    r12 = np.zeros_like(t12)
    r21 = np.zeros_like(t21)
    r22 = np.ones_like(t22)

    b11, b12, b21, b22 = t11, t12, t21, t22
    n = n_cells
    while n > 0:
        if n & 1:
            nr11 = r11 * b11 + r12 * b21
            nr12 = r11 * b12 + r12 * b22
            nr21 = r21 * b11 + r22 * b21
            nr22 = r21 * b12 + r22 * b22
            r11, r12, r21, r22 = nr11, nr12, nr21, nr22
        nb11 = b11 * b11 + b12 * b21
        nb12 = b11 * b12 + b12 * b22
        nb21 = b21 * b11 + b22 * b21
        nb22 = b21 * b12 + b22 * b22
        b11, b12, b21, b22 = nb11, nb12, nb21, nb22
        n >>= 1

    omega = 2.0 * np.pi * np.asarray(freqs_hz, dtype=np.float64)
    wz0 = omega * host_mat.impedance
    denom = (r11 + r22) + 1j * (r21 / wz0 - wz0 * r12)
    t_amp = 2.0 / denom
    trans_power = np.abs(t_amp) ** 2
    trans_db = 10.0 * np.log10(np.clip(trans_power, 1e-16, 1.0))
    return trans_power, trans_db


def extract_bandgaps(
    half_trace: np.ndarray, freqs_hz: np.ndarray, min_width_hz: float = 500.0
) -> List[Tuple[float, float]]:
    """Extract contiguous bandgap intervals [(f_low, f_high), ...] where |half_trace| > 1."""
    mask = np.abs(half_trace) > 1.0
    gaps: List[Tuple[float, float]] = []
    in_gap = False
    start_f = 0.0
    for i, val in enumerate(mask):
        if val and not in_gap:
            in_gap = True
            # Linear interpolation for sub-grid boundary accuracy
            if i > 0:
                y0, y1 = abs(half_trace[i - 1]), abs(half_trace[i])
                frac = (1.0 - y0) / (y1 - y0 + 1e-15)
                start_f = freqs_hz[i - 1] + frac * (freqs_hz[i] - freqs_hz[i - 1])
            else:
                start_f = freqs_hz[i]
        elif not val and in_gap:
            in_gap = False
            y0, y1 = abs(half_trace[i - 1]), abs(half_trace[i])
            frac = (1.0 - y0) / (y1 - y0 + 1e-15)
            end_f = freqs_hz[i - 1] + frac * (freqs_hz[i] - freqs_hz[i - 1])
            if end_f - start_f >= min_width_hz:
                gaps.append((float(start_f), float(end_f)))
    if in_gap:
        end_f = float(freqs_hz[-1])
        if end_f - start_f >= min_width_hz:
            gaps.append((float(start_f), end_f))
    return gaps


def summarize_bandgap_features(
    half_trace: np.ndarray, freqs_hz: np.ndarray
) -> Dict[str, float]:
    """Compute summary metrics of bandgaps for one structure."""
    gaps = extract_bandgaps(half_trace, freqs_hz)
    f_span = float(freqs_hz[-1] - freqs_hz[0])
    total_gap = sum(hi - lo for lo, hi in gaps)
    gap_ratio = total_gap / f_span if f_span > 0 else 0.0

    # Primary (widest) bandgap and first bandgap
    if gaps:
        first_lo, first_hi = gaps[0]
        widest_lo, widest_hi = max(gaps, key=lambda g: g[1] - g[0])
    else:
        first_lo = first_hi = widest_lo = widest_hi = 0.0

    # Spatial attenuation constant alpha*a = arccosh(max(|half_trace|, 1))
    alpha_a = np.arccosh(np.maximum(np.abs(half_trace), 1.0))

    return {
        "num_gaps": float(len(gaps)),
        "first_low_khz": first_lo / 1e3,
        "first_high_khz": first_hi / 1e3,
        "first_width_khz": (first_hi - first_lo) / 1e3,
        "widest_low_khz": widest_lo / 1e3,
        "widest_high_khz": widest_hi / 1e3,
        "widest_width_khz": (widest_hi - widest_lo) / 1e3,
        "total_gap_ratio": gap_ratio,
        "max_alpha_a": float(np.max(alpha_a)),
    }


def compute_bloch_dispersion(
    structure: np.ndarray,
    freqs_hz: np.ndarray,
    lattice_a: float = 0.02,
    mat0: Material = EPOXY,
    mat1: Material = STEEL,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return real Bloch wavenumber k_re * a / pi and imaginary attenuation k_im * a."""
    ht = compute_half_trace_batch(
        structure[None, :], freqs_hz, lattice_a=lattice_a, mat0=mat0, mat1=mat1
    )[0]
    k_re_norm = np.arccos(np.clip(ht, -1.0, 1.0)) / np.pi  # in [0, 1]
    k_im_a = np.arccosh(np.maximum(np.abs(ht), 1.0))
    return k_re_norm, k_im_a
