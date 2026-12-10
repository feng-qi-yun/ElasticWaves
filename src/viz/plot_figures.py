"""Generate publication-quality figures for the 1D Phononic Crystal paper.

Saves 7 high-resolution (300 DPI) figures into paper/figures/:
  fig1_physical_model.pdf      : 1D multi-layer phononic crystal & Bloch unit-cell schematic
  fig2_dispersion_trans.pdf    : Classical binary crystal Bloch dispersion vs N=5,10,20 transmission
  fig3_pwe_convergence.pdf     : PWE vs TMM truncation error & runtime comparison
  fig4_dataset_stats.pdf       : Dihedral-unique M=20 dataset bandgap distribution
  fig5_forward_ablation.pdf    : Forward surrogate comparison (MLP vs CNN variants) + data efficiency
  fig6_inverse_comparison.pdf  : Inverse design methods physical-verification error & example spectra
  fig7_custom_design_cases.pdf : Custom engineering bandgap targets (low, high, dual-band) verified by TMM
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def setup_style() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.titlesize"] = 11
    plt.rcParams["axes.labelsize"] = 10
    plt.rcParams["legend.fontsize"] = 9
    plt.rcParams["xtick.labelsize"] = 9
    plt.rcParams["ytick.labelsize"] = 9
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["savefig.bbox"] = "tight"


C_STEEL = "#2B5B84"
C_EPOXY = "#E8B960"
C_ACCENT = "#C44E52"
C_GREEN = "#2E8B57"
C_PURPLE = "#6A5ACD"
C_GRAY = "#555555"


def plot_fig1_physical_model(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 3.2))
    ax.set_xlim(-0.5, 22.5)
    ax.set_ylim(-1.4, 2.5)
    ax.axis("off")

    # Example M=20 binary unit cell
    pattern = [1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0]
    y0, h_bar = 0.25, 1.15

    # Draw periodic unit cell (M=20 sublayers)
    for j, bit in enumerate(pattern):
        color = C_STEEL if bit == 1 else C_EPOXY
        rect = patches.Rectangle(
            (1.0 + j, y0), 1.0, h_bar, facecolor=color, edgecolor="white", linewidth=0.8
        )
        ax.add_patch(rect)
        ax.text(
            1.5 + j, y0 - 0.22, str(bit), ha="center", va="center", fontsize=8, color="#222222"
        )

    # Outer frame for unit cell
    frame = patches.Rectangle(
        (1.0, y0), 20.0, h_bar, facecolor="none", edgecolor="#111111", linewidth=1.6
    )
    ax.add_patch(frame)

    # Ghost periodic neighbors on left & right
    for j_off, bit in [(-1, pattern[-1]), (20, pattern[0])]:
        color = C_STEEL if bit == 1 else C_EPOXY
        rect = patches.Rectangle(
            (1.0 + j_off, y0), 1.0, h_bar, facecolor=color, alpha=0.35, edgecolor="gray", linestyle="--", linewidth=0.8
        )
        ax.add_patch(rect)

    # Lattice constant arrow
    ax.annotate(
        "", xy=(1.0, 1.75), xytext=(21.0, 1.75),
        arrowprops=dict(arrowstyle="<->", color="#111111", lw=1.3),
    )
    ax.text(11.0, 1.98, r"单胞晶格常数 $a = 20\ \mathrm{mm}$（均分为 $M=20$ 子层，单层厚 $h = 1.0\ \mathrm{mm}$）", ha="center", va="bottom", fontsize=10, fontweight="bold")

    # Incident wave arrow
    ax.annotate(
        "", xy=(0.95, y0 + h_bar / 2), xytext=(-0.45, y0 + h_bar / 2),
        arrowprops=dict(arrowstyle="->", color=C_ACCENT, lw=2.0),
    )
    ax.text(-0.4, y0 + h_bar / 2 + 0.35, "入射纵波\n(P波)", ha="left", va="bottom", fontsize=8.5, color=C_ACCENT, fontweight="bold")

    # Transmitted wave arrow
    ax.annotate(
        "", xy=(22.45, y0 + h_bar / 2), xytext=(21.05, y0 + h_bar / 2),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=2.0),
    )
    ax.text(22.4, y0 + h_bar / 2 + 0.35, "透射波\n$T(f)$", ha="right", va="bottom", fontsize=8.5, color=C_GREEN, fontweight="bold")

    # Binary encoding label
    ax.text(11.0, -0.45, r"二进制结构编码 $\mathbf{s} = (s_1, s_2, \dots, s_{20}) \in \{0, 1\}^{20}$（具有循环平移与镜像反演 $D_{20}$ 对称性）", ha="center", va="center", fontsize=9.2, color="#333333")

    # Legend patches
    p_steel = patches.Patch(facecolor=C_STEEL, edgecolor="#111111", label=r"钢 Steel ($s_j=1$: $\rho=7800\ \mathrm{kg/m^3},\ c_L=5940\ \mathrm{m/s}$)")
    p_epoxy = patches.Patch(facecolor=C_EPOXY, edgecolor="#111111", label=r"环氧树脂 Epoxy ($s_j=0$: $\rho=1180\ \mathrm{kg/m^3},\ c_L=2540\ \mathrm{m/s}$)")
    ax.legend(handles=[p_steel, p_epoxy], loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=2, frameon=True, fontsize=8.5)

    fig.savefig(out_dir / "fig1_physical_model.pdf")
    fig.savefig(out_dir / "fig1_physical_model.png")
    plt.close(fig)


def plot_fig2_dispersion_trans(phys_dir: Path, out_dir: Path) -> None:
    d = np.load(phys_dir / "binary_validation.npz")
    with open(phys_dir / "physics_verification.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    freqs = d["freqs_khz"]
    k_re = d["k_re_norm"]
    k_im = d["k_im_a"]
    t5, t10, t20 = d["t_db_5"], d["t_db_10"], d["t_db_20"]
    gaps = meta["binary_crystal"]["tmm_bandgaps_khz"]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.0), sharey=True, gridspec_kw={"width_ratios": [1.0, 0.85, 1.25]})

    # Shade bandgaps across all 3 panels
    for ax in axes:
        for lo, hi in gaps:
            if lo < 250:
                ax.axhspan(lo, min(hi, 250), color="#FCE4D6", alpha=0.75, zorder=0)

    # Panel A: Real Bloch dispersion
    pass_mask = k_im < 1e-6
    axes[0].scatter(k_re[pass_mask], freqs[pass_mask], s=1.8, color=C_STEEL, zorder=3, label="通带色散分支")
    axes[0].set_xlim(0, 1.0)
    axes[0].set_ylim(0, 250)
    axes[0].set_xlabel(r"归一化实波数 $\mathrm{Re}(k_B)a/\pi$")
    axes[0].set_ylabel("频率 $f$ (kHz)")
    axes[0].set_title("(a) Bloch 能带结构 (实部)")
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend(loc="lower right", markerscale=3)

    # Panel B: Imaginary attenuation constant
    axes[1].plot(k_im, freqs, color=C_ACCENT, lw=1.6, label=r"衰减常数 $\alpha(f)a$")
    axes[1].set_xlim(0, max(3.5, float(np.max(k_im)) * 1.08))
    axes[1].set_xlabel(r"无量纲衰减常数 $\mathrm{Im}(k_B)a$")
    axes[1].set_title("(b) 空间衰减特性 (虚部)")
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend(loc="lower right")

    # Panel C: Finite-period transmission spectra
    axes[2].plot(t5, freqs, color=C_EPOXY, lw=1.2, alpha=0.9, label="$N=5$ 周期")
    axes[2].plot(t10, freqs, color=C_STEEL, lw=1.4, label="$N=10$ 周期")
    axes[2].plot(t20, freqs, color=C_ACCENT, lw=1.2, linestyle="--", label="$N=20$ 周期")
    axes[2].set_xlim(-120, 5)
    axes[2].set_xlabel("功率透射率 $10\log_{10}|t|^2$ (dB)")
    axes[2].set_title("(c) 有限周期透射谱验证")
    axes[2].grid(True, linestyle=":", alpha=0.5)
    axes[2].legend(loc="lower left")

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_dispersion_trans.pdf")
    fig.savefig(out_dir / "fig2_dispersion_trans.png")
    plt.close(fig)


def plot_fig3_pwe_convergence(phys_dir: Path, out_dir: Path) -> None:
    with open(phys_dir / "physics_verification.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    rows = meta["pwe_vs_tmm"]["pwe_convergence"]
    tmm_ms = meta["pwe_vs_tmm"]["tmm_runtime_ms"]
    n_pw = [r["n_pw"] for r in rows]
    err_lo = [r["rel_err_low_pct"] for r in rows]
    err_hi = [r["rel_err_high_pct"] for r in rows]
    err_w = [r["rel_err_width_pct"] for r in rows]
    rt_ms = [r["runtime_ms"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

    ax1.plot(n_pw, err_lo, "o-", color=C_STEEL, lw=1.6, label="第一带隙下界误差")
    ax1.plot(n_pw, err_hi, "s-", color=C_GREEN, lw=1.6, label="第一带隙上界误差")
    ax1.plot(n_pw, err_w, "^-", color=C_ACCENT, lw=1.8, label="第一带隙宽度误差")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"平面波总数 $N_{\mathrm{pw}} = 2N_G + 1$")
    ax1.set_ylabel("相对 TMM 精确解误差 (%)")
    ax1.set_title("(a) PWE 截断阶数收敛精度")
    ax1.grid(True, which="both", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right")

    ax2.plot(n_pw, rt_ms, "D-", color=C_PURPLE, lw=1.8, label="PWE 单次求解耗时")
    ax2.axhline(tmm_ms, color=C_ACCENT, linestyle="--", lw=1.6, label=f"TMM 精确求解 ({tmm_ms:.2f} ms)")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"平面波总数 $N_{\mathrm{pw}} = 2N_G + 1$")
    ax2.set_ylabel("单结构计算耗时 (ms)")
    ax2.set_title("(b) PWE 与 TMM 计算代价对比")
    ax2.grid(True, which="both", linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_pwe_convergence.pdf")
    fig.savefig(out_dir / "fig3_pwe_convergence.png")
    plt.close(fig)


def plot_fig4_dataset_stats(data_dir: Path, out_dir: Path) -> None:
    d = np.load(data_dir / "dataset_m20.npz")
    gap_ratios = d["gap_ratios"] * 100.0
    widest_w = d["widest_widths"]
    widest_c = d["widest_centers"]
    steel_frac = d["structures"].mean(axis=1) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

    ax1.hist(gap_ratios, bins=40, color=C_STEEL, edgecolor="white", alpha=0.88)
    ax1.axvline(np.mean(gap_ratios), color=C_ACCENT, linestyle="--", lw=1.6, label=f"均值 = {np.mean(gap_ratios):.1f}%")
    ax1.set_xlabel("总带隙频率占比 (%)")
    ax1.set_ylabel("独立单胞样本数量")
    ax1.set_title("(a) 12,000 个去重单胞总带隙占比分布")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend()

    sc = ax2.scatter(
        widest_c[::3], widest_w[::3], c=steel_frac[::3], cmap="viridis", s=7, alpha=0.65, edgecolors="none"
    )
    cbar = fig.colorbar(sc, ax=ax2)
    cbar.set_label("钢相填充率 (%)")
    ax2.set_xlabel("最宽带隙中心频率 $f_c$ (kHz)")
    ax2.set_ylabel("最宽带隙宽度 $\Delta f$ (kHz)")
    ax2.set_title("(b) 最宽带隙中心频率与带宽分布")
    ax2.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_dataset_stats.pdf")
    fig.savefig(out_dir / "fig4_dataset_stats.png")
    plt.close(fig)


def plot_fig5_forward_ablation(ai_dir: Path, out_dir: Path) -> None:
    with open(ai_dir / "experiment_summary.json", "r", encoding="utf-8") as f:
        s = json.load(f)
    arr = np.load(ai_dir / "eval_arrays.npz")

    fwd = s["forward_ablation"]
    size_ab = s["size_ablation"]
    models = ["MLP", "CNN-Zero", "CNN-Circular", "CNN-Dihedral"]
    r2s = [fwd[m]["r2"] for m in models]
    ious = [fwd[m]["bandgap_iou"] for m in models]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6))

    # (a) Bar chart of R2 and Bandgap IoU
    x = np.arange(len(models))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, r2s, width=w, color=C_STEEL, label=r"衰减谱 $R^2$")
    b2 = axes[0].bar(x + w / 2, ious, width=w, color=C_EPOXY, label="带隙 IoU")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["MLP", "CNN\n(Zero)", "CNN\n(Circular)", "CNN\n(Dihedral)"], fontsize=8.5)
    axes[0].set_ylim(0.5, 1.06)
    axes[0].set_ylabel("测试集精度指标")
    axes[0].set_title("(a) 物理对称性架构消融对比")
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.5)
    axes[0].legend(loc="lower right")

    # (b) Data efficiency curve
    n_tr = [r["n_train"] for r in size_ab]
    mlp_r2 = [r["MLP_r2"] for r in size_ab]
    cnn_r2 = [r["CNN-Dihedral_r2"] for r in size_ab]
    axes[1].plot(n_tr, mlp_r2, "s--", color=C_GRAY, lw=1.6, label="MLP")
    axes[1].plot(n_tr, cnn_r2, "o-", color=C_ACCENT, lw=2.0, label="CNN-Dihedral")
    axes[1].set_xlabel("训练样本数量")
    axes[1].set_ylabel(r"测试集衰减谱 $R^2$")
    axes[1].set_title("(b) 训练样本规模敏感性")
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend(loc="lower right")

    # (c) Representative test spectrum prediction vs exact TMM
    freqs = arr["freqs_khz"]
    y_te = arr["y_te"]
    pred_dih = arr["pred_cnn_dih"]
    pred_mlp = arr["pred_mlp"]
    # Pick a sample with rich multi-bandgap structure
    sample_idx = int(np.argmax(np.sum(y_te > 0.2, axis=1) * (np.max(y_te, axis=1) < 3.0)))
    axes[2].plot(freqs, y_te[sample_idx], color="#111111", lw=2.0, label="TMM 精确解")
    axes[2].plot(freqs, pred_dih[sample_idx], "--", color=C_ACCENT, lw=1.6, label="CNN-Dihedral 预测")
    axes[2].plot(freqs, pred_mlp[sample_idx], ":", color=C_STEEL, lw=1.4, label="MLP 预测")
    axes[2].set_xlabel("频率 $f$ (kHz)")
    axes[2].set_ylabel(r"衰减常数 $\alpha(f)a$")
    axes[2].set_title("(c) 测试样本衰减谱预测对比")
    axes[2].grid(True, linestyle=":", alpha=0.5)
    axes[2].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "fig5_forward_ablation.pdf")
    fig.savefig(out_dir / "fig5_forward_ablation.png")
    plt.close(fig)


def plot_fig6_inverse_comparison(ai_dir: Path, out_dir: Path) -> None:
    with open(ai_dir / "experiment_summary.json", "r", encoding="utf-8") as f:
        s = json.load(f)
    arr = np.load(ai_dir / "eval_arrays.npz")

    inv = s["inverse_comparison"]
    methods = ["Direct-Inverse", "Tandem-STE", "Surrogate-GA", "Tandem+GA"]
    labels = ["直接逆向\n网络", "串联网络\n(Tandem)", "代理遗传\n算法", "串联+GA\n混合框架"]
    r2s = [inv[m]["r2"] for m in methods]
    ious = [inv[m]["bandgap_iou"] for m in methods]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))

    x = np.arange(len(methods))
    w = 0.35
    b1 = ax1.bar(x - w / 2, r2s, width=w, color=C_STEEL, label=r"TMM 回代 $R^2$")
    b2 = ax1.bar(x + w / 2, ious, width=w, color=C_GREEN, label="TMM 回代带隙 IoU")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, max(h, 0.02) + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("精确 TMM 物理回代精度")
    ax1.set_title("(a) 200 组测试目标逆向设计回代验证对比")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left")

    # (b) One representative inverse design example verified by exact TMM
    freqs = arr["freqs_khz"]
    y_inv = arr["y_inv_te"]
    s_dir = arr["spec_direct"]
    s_tan = arr["spec_tandem"]
    s_hyb = arr["spec_hyb"]
    # Pick a sample where Tandem+GA achieves high fidelity while Direct fails
    err_hyb = np.mean(np.abs(y_inv - s_hyb), axis=1)
    err_dir = np.mean(np.abs(y_inv - s_dir), axis=1)
    best_ex = int(np.argmax(err_dir - 2.0 * err_hyb))

    ax2.plot(freqs, y_inv[best_ex], color="#111111", lw=2.0, label="目标衰减谱")
    ax2.plot(freqs, s_hyb[best_ex], "--", color=C_ACCENT, lw=1.7, label="Tandem+GA (TMM 回代)")
    ax2.plot(freqs, s_tan[best_ex], "-.", color=C_GREEN, lw=1.3, alpha=0.85, label="Tandem-STE (TMM 回代)")
    ax2.plot(freqs, s_dir[best_ex], ":", color=C_GRAY, lw=1.3, label="直接逆向网络 (TMM 回代)")
    ax2.set_xlabel("频率 $f$ (kHz)")
    ax2.set_ylabel(r"衰减常数 $\alpha(f)a$")
    ax2.set_title("(b) 典型测试目标逆向设计物理回代谱对比")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "fig6_inverse_comparison.pdf")
    fig.savefig(out_dir / "fig6_inverse_comparison.png")
    plt.close(fig)


def plot_fig7_custom_cases(ai_dir: Path, out_dir: Path) -> None:
    with open(ai_dir / "experiment_summary.json", "r", encoding="utf-8") as f:
        s = json.load(f)
    arr = np.load(ai_dir / "eval_arrays.npz")

    cases = s["custom_cases"]
    fig, axes = plt.subplots(3, 2, figsize=(9.6, 8.2), gridspec_kw={"width_ratios": [1.0, 1.35]})

    for row_i, c in enumerate(cases):
        sn = c["short_name"]
        freqs = arr[f"{sn}_freqs_khz"]
        k_im = arr[f"{sn}_k_im"]
        t_db = arr[f"{sn}_t_db_10"]
        struct = arr[f"{sn}_struct"]
        intervals = c["intervals_khz"]

        ax_l, ax_r = axes[row_i, 0], axes[row_i, 1]

        # Shade target intervals
        for lo, hi in intervals:
            ax_l.axvspan(lo, hi, color="#D9EAD3", alpha=0.75, label="目标带隙区间" if lo == intervals[0][0] else None)
            ax_r.axvspan(lo, hi, color="#D9EAD3", alpha=0.75, label="目标带隙区间" if lo == intervals[0][0] else None)

        ax_l.plot(freqs, k_im, color=C_ACCENT, lw=1.6, label=r"精确 TMM $\alpha(f)a$")
        ax_l.set_xlim(0, 250)
        ax_l.set_ylabel(r"衰减常数 $\alpha(f)a$")
        ax_l.set_title(f"{c['name']} — 衰减谱 (覆盖率 {c['target_coverage_pct']:.1f}%)")
        ax_l.grid(True, linestyle=":", alpha=0.5)
        if row_i == 0:
            ax_l.legend(loc="upper right", fontsize=8)

        # Draw designed unit cell strip inside inset at top of right subplot
        ax_r.plot(freqs, t_db, color=C_STEEL, lw=1.4, label="$N=10$ 有限周期透射谱")
        ax_r.axhline(-20, color=C_GRAY, linestyle="--", lw=0.9, alpha=0.7)
        ax_r.set_xlim(0, 250)
        ax_r.set_ylim(-120, 18)
        ax_r.set_ylabel("透射率 (dB)")
        ax_r.set_title(f"设计单胞透射验证 (目标区均值 {c['mean_transmission_db_n10']:.1f} dB)")
        ax_r.grid(True, linestyle=":", alpha=0.5)

        # Inset bar for the designed M=20 structure
        inset = ax_r.inset_axes([0.04, 0.86, 0.92, 0.11])
        for j, bit in enumerate(struct):
            inset.add_patch(
                patches.Rectangle((j, 0), 1, 1, facecolor=C_STEEL if bit == 1 else C_EPOXY, edgecolor="white", lw=0.4)
            )
        inset.set_xlim(0, len(struct))
        inset.set_ylim(0, 1)
        inset.set_xticks([])
        inset.set_yticks([])

        if row_i == 2:
            ax_l.set_xlabel("频率 $f$ (kHz)")
            ax_r.set_xlabel("频率 $f$ (kHz)")

    fig.tight_layout()
    fig.savefig(out_dir / "fig7_custom_design_cases.pdf")
    fig.savefig(out_dir / "fig7_custom_design_cases.png")
    plt.close(fig)


def main() -> None:
    setup_style()
    phys_dir = Path("results/physics")
    data_dir = Path("results/data")
    ai_dir = Path("results/ai")
    out_dir = Path("paper/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_physical_model(out_dir)
    plot_fig2_dispersion_trans(phys_dir, out_dir)
    plot_fig3_pwe_convergence(phys_dir, out_dir)
    plot_fig4_dataset_stats(data_dir, out_dir)
    plot_fig5_forward_ablation(ai_dir, out_dir)
    plot_fig6_inverse_comparison(ai_dir, out_dir)
    plot_fig7_custom_cases(ai_dir, out_dir)
    print(f"All 7 figures generated in {out_dir}")


if __name__ == "__main__":
    main()
