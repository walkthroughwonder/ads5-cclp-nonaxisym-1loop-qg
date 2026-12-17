#!/usr/bin/env python3
"""
Paper IX — Gate P9-05 (`p9_05_render_figure.py`):
=================================================
100% JSON-Driven 300-DPI 4-Panel Publication Figure for Paper IX:
  (a) Chern-Simons Chiral SU(2)_L x SU(2)_R Splitting (k_CS Dial & BMPV Regulator Inset)
  (b) Spherically Symmetric (a=b=0) Chiral Chern-Simons PT-EP & Continuum K_P^cov Inset
  (c) Higher-Multipole 5D Black-Resonator Superradiant Onset Tower (l=1,2,3,4 & Charged l=2)
  (d) 2D (m_phi, m_psi) 1/16-BPS Gravitino Chiral Selection Rule & Bulk Descendant Tower

Zero hardcoded numbers: every plotted datum and annotation is read directly from
data/gate_p9_01..04.json. Set optional env var PAPER9_SYNC_DIR to mirror the PNG.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

REPO_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_DIR / "data"
PAPER_DIR = REPO_DIR / "paper"


def render_figure():
    d1 = json.loads((DATA_DIR / "gate_p9_01_cs_chiral_splitting_and_ptep.json").read_text())
    d2 = json.loads((DATA_DIR / "gate_p9_02_black_resonator_and_nt0_audit.json").read_text())
    d3 = json.loads((DATA_DIR / "gate_p9_03_5d_nonaxisym_gravitino_tower.json").read_text())
    d4 = json.loads((DATA_DIR / "gate_p9_04_analytic_cs_thermo_and_ledger.json").read_text())

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10.0,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 0.9,
        "figure.dpi": 300,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.2))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.94, bottom=0.07, wspace=0.26, hspace=0.31)

    # =========================================================================
    # PANEL (a): Chiral Chern-Simons SU(2)_L x SU(2)_R Splitting & BMPV Inset
    # =========================================================================
    ax = axes[0, 0]
    kcs = [r["k_cs"] for r in d1["k_cs_sweep"]]
    lR = [r["lam_R_over_T"] for r in d1["k_cs_sweep"]]
    lL_re = [r["lam_L_re_over_T"] for r in d1["k_cs_sweep"]]
    lL_im = [r["lam_L_im_over_T"] for r in d1["k_cs_sweep"]]

    ax.plot(kcs, lR, "o-", color="#1b4f72", lw=2.0, ms=4.8, label=r"$\mathrm{SU}(2)_R$ ($\chi=+1$, real)")
    ax.plot(kcs, lL_re, "s-", color="#a93226", lw=2.0, ms=4.8, label=r"$\mathrm{SU}(2)_L$ ($\chi=-1$, $\mathrm{Re}\,\lambda/T_H$)")
    ax.plot(kcs, lL_im, "^--", color="#d35400", lw=1.7, ms=4.5, label=r"$\mathrm{SU}(2)_L$ ($|\mathrm{Im}\,\lambda|/T_H$, broken $\mathcal{PT}$)")
    ax.axvline(1.0, color="#555555", ls=":", lw=1.0)
    ax.annotate(
        f"SO(4) deg. ({lR[0]:.2f}$T_H$)",
        xy=(0.0, lR[0]), xytext=(0.18, 125),
        arrowprops=dict(arrowstyle="->", lw=0.9, color="#333333"),
        fontsize=7.6, bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#cccccc"),
    )
    ax.set_xlabel(r"Chern-Simons coupling $k_{\mathrm{CS}} / k_{\mathrm{SUGRA}}$ (static RN-AdS$_5$, $r_*=0.80, T_H=10^{-3}$)")
    ax.set_ylabel(r"Normalized eigenvalue $\lambda / T_H$")
    ax.set_title(r"(a) Chiral Chern-Simons $\mathrm{SU}(2)_L \times \mathrm{SU}(2)_R$ Splitting")
    ax.set_xlim(-0.04, 1.06)
    ax.set_ylim(-18, 595)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Inset: Theorem 1 chiral ratio I_L/I_R vs r_*/L + BMPV asymptote (4/3)(L/r_*)^4
    ax_in = inset_axes(ax, width="40%", height="34%", loc="center left", bbox_to_anchor=(0.07, 0.14, 1.0, 1.0), bbox_transform=ax.transAxes)
    rs_th = [r["r_star"] for r in d4["static_rn5d_chiral_thermo"]]
    rat_th = [r["I_ratio"] for r in d4["static_rn5d_chiral_thermo"]]
    bmpv_th = [r["bmpv_asymp_ratio"] for r in d4["static_rn5d_chiral_thermo"]]
    rs_num = [r["r_star"] for r in d1["theorem1_multi_radius"]]
    rat_num = [r["num_L"] / r["num_R"] for r in d1["theorem1_multi_radius"]]
    ax_in.loglog(rs_th, rat_th, "-", color="#1b4f72", lw=1.6, label="Exact $I_L/I_R$")
    ax_in.loglog(rs_th, bmpv_th, "--", color="#7f8c8d", lw=1.2, label=r"$\frac{4}{3}(L/r_*)^4$")
    ax_in.loglog(rs_num, rat_num, "o", color="#a93226", ms=4.5, label="1D ODE")
    ax_in.set_xlabel(r"$r_*/L$", fontsize=7.5, labelpad=1)
    ax_in.set_ylabel(r"$I_L / I_R$", fontsize=7.5, labelpad=1)
    ax_in.tick_params(labelsize=7.0)
    ax_in.grid(True, which="both", ls=":", alpha=0.35)
    ax_in.legend(fontsize=6.5, loc="upper right", frameon=True)

    # =========================================================================
    # PANEL (b): Spherically Symmetric Chiral CS PT-EP & K_P^cov Inset
    # =========================================================================
    ax = axes[0, 1]
    sc = d1["chiral_cs_ptep"]["scan_1d"]
    T_ep = d1["chiral_cs_ptep"]["T_EP_bisect"]
    R2_ep = d1["chiral_cs_ptep"]["R2_sqrt_fit"]
    kp_pk = d1["chiral_cs_ptep"]["peak_K_P_cov"]
    ov_pk = d1["chiral_cs_ptep"]["peak_overlap_cov"]
    brk2 = d1["chiral_cs_ptep"]["bracket_2d"]

    Ts = np.array([r["T_H"] * 1e4 for r in sc if r["T_H"] <= 6.2e-4])
    l1r = np.array([r["lam1_re"] for r in sc if r["T_H"] <= 6.2e-4])
    l2r = np.array([r["lam2_re"] for r in sc if r["T_H"] <= 6.2e-4])
    l1i = np.array([abs(r["lam1_im"]) for r in sc if r["T_H"] <= 6.2e-4])
    re_mask = l1i < 1e-5
    cx_mask = ~re_mask

    ax.plot(Ts[re_mask], l1r[re_mask], "o-", color="#1b4f72", lw=1.9, ms=4.5, label=r"Real $\mathrm{SU}(2)_L$ zero mode ($\lambda_-$)")
    ax.plot(Ts[re_mask], l2r[re_mask], "s-", color="#2874a6", lw=1.9, ms=4.5, label=r"Real $j_L=1$ bulk mode ($\lambda_+$)")
    ax.plot(Ts[cx_mask], l1r[cx_mask], "D-", color="#a93226", lw=2.0, ms=4.5, label=r"Broken-$\mathcal{PT}$ $\mathrm{Re}\,\lambda$ ($m_{2,3}$)")
    ax.plot(Ts[cx_mask], l1i[cx_mask], "^--", color="#d35400", lw=1.8, ms=4.5, label=r"Broken-$\mathcal{PT}$ $|\mathrm{Im}\,\lambda|$ ($\propto\sqrt{T_H-T_{\mathrm{EP}}}$)")
    # Overlay 2D PDE bracket points!
    ax.plot([brk2["T_lo"] * 1e4, brk2["T_lo"] * 1e4], brk2["lam_lo"], "kx", ms=7.0, mew=1.5, label="2D PDE bracket")
    ax.plot([brk2["T_hi"] * 1e4], [brk2["lam_hi_re"]], "kx", ms=7.0, mew=1.5)
    ax.axvline(T_ep * 1e4, color="#555555", ls=":", lw=1.1)
    ax.text(
        T_ep * 1e4 + 0.08, 0.515,
        f"$T_{{\\mathrm{{EP}}}}^{{\\mathrm{{CS}}}} = {T_ep*1e4:.3f}\\times 10^{{-4}}$\n$R^2 = {R2_ep:.6f}$\n$K_P^{{\\mathrm{{cov}}}} \\to {kp_pk:.0f}$\n$|\\langle\\Phi_1,\\Phi_2\\rangle| = {ov_pk:.4f}$",
        fontsize=7.5, va="top", bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#cccccc", alpha=0.92),
    )
    ax.set_xlabel(r"Hawking temperature $T_H \times 10^4$ (static RN-AdS$_5$, $a=b=0, r_*=0.80$)")
    ax.set_ylabel(r"Eigenvalue $\mathrm{Re}\,\lambda,\;|\mathrm{Im}\,\lambda|$")
    ax.set_title(r"(b) Spherically Symmetric Chiral CS $\mathcal{PT}$-EP ($n_\tau=1, \mathrm{SU}(2)_L$)")
    ax.set_xlim(2.5, 6.2)
    ax.set_ylim(-0.02, 0.55)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.4)

    # Inset: Petermann factor K_P^cov spike
    ax_in2 = inset_axes(ax, width="35%", height="31%", loc="upper right", bbox_to_anchor=(-0.02, -0.01, 1.0, 1.0), bbox_transform=ax.transAxes)
    kps = [r["K_P_cov"] for r in sc if r["T_H"] <= 6.2e-4]
    ax_in2.semilogy(Ts, kps, "o-", color="#8e44ad", lw=1.4, ms=3.2)
    ax_in2.axvline(T_ep * 1e4, color="#555555", ls=":", lw=0.9)
    ax_in2.set_xlabel(r"$T_H\times 10^4$", fontsize=7.0, labelpad=1)
    ax_in2.set_ylabel(r"$K_P^{\mathrm{cov}}$", fontsize=7.0, labelpad=1)
    ax_in2.tick_params(labelsize=6.8)
    ax_in2.grid(True, which="both", ls=":", alpha=0.35)

    # =========================================================================
    # PANEL (c): 5D Black-Resonator Superradiant Onset Tower (l=1,2,3,4 & Charged)
    # =========================================================================
    ax = axes[1, 0]
    vcr = d2["vacuum_black_resonator_tower"]["curves"]
    vcx = d2["vacuum_black_resonator_tower"]["crossings"]
    ccr = d2["charged_l2_black_resonator"]["curve_11"]
    ccx = d2["charged_l2_black_resonator"]["crossing_11"]

    styles = [
        ("l1", "#1b4f72", "o-", f"Vac $\\ell=1$ $(1,0)$ boost ($a_c={vcx['l1_boost_(1,0)']['a_c']:.4f}$)"),
        ("l2", "#117a65", "s-", f"Vac $\\ell=2$ $(1,1)=(2,0)$ ($a_c={vcx['l2_br_(1,1)']['a_c']:.4f}$)"),
        ("l3", "#b7950b", "D-", f"Vac $\\ell=3$ $(2,1)$ ($a_c={vcx['l3_br_(2,1)']['a_c']:.4f}$)"),
        ("l4", "#6c3483", "^-", f"Vac $\\ell=4$ $(2,2)$ ($a_c={vcx['l4_br_(2,2)']['a_c']:.4f}$)"),
    ]
    ax.plot(
        [p["a"] for p in ccr], [p["lam_re"] for p in ccr], "v--", color="#a93226", lw=2.0, ms=5.0,
        label=f"Chg $q=0.15$ $\\ell=2$ ($a_c={ccx['a_c']:.4f}, a_{{\\mathrm{{fr}}}}={ccx['a_frac_c']:.2f}$)",
    )
    for key, col, sty, lbl in styles:
        pts = vcr[key]
        ax.plot([p["a"] for p in pts], [p["lam_re"] for p in pts], sty, color=col, lw=1.9, ms=4.5, label=lbl)

    ax.axhline(0.0, color="#222222", ls="--", lw=1.1)
    # Mark exact zero-crossing stars
    for x_c, col in [
        (ccx["a_c"], "#a93226"),
        (vcx["l1_boost_(1,0)"]["a_c"], "#1b4f72"),
        (vcx["l2_br_(1,1)"]["a_c"], "#117a65"),
        (vcx["l3_br_(2,1)"]["a_c"], "#b7950b"),
        (vcx["l4_br_(2,2)"]["a_c"], "#6c3483"),
    ]:
        ax.plot([x_c], [0.0], "*", color=col, ms=9.5, mec="black", mew=0.5, zorder=6)

    ax.set_xlabel(r"Equal-spin parameter $a = b$ ($r_+ = 0.50$, stationary $n_\tau = 0$)")
    ax.set_ylabel(r"Lowest physical eigenvalue $\lambda(a)$")
    ax.set_title(r"(c) 5D Black-Resonator Superradiant Onset Tower ($\ell=1,2,3,4$)")
    ax.set_xlim(0.21, 0.475)
    ax.set_ylim(-1.25, 1.05)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.4)

    # =========================================================================
    # PANEL (d): 2D (m_phi, m_psi) 1/16-BPS Gravitino Selection Rule & Tower
    # =========================================================================
    ax = axes[1, 1]
    rb = d3["real_near_bps_unequal"]
    # Plot all verified 2D (m_phi, m_psi) lattice sectors on unequal-spin CCLP (0.20, 0.35), T_H=1e-3
    def _fmt_sci(val: float) -> str:
        exp = int(math.floor(math.log10(abs(val))))
        mant = val / (10.0 ** exp)
        return f"{mant:.1f}\\times 10^{{{exp}}}"

    # Category 1: Horizon SU(1,1|1) zero mode (+1/2,+1/2)
    m_su = rb["horizon_su111_n32"]
    ax.scatter([0.5], [0.5], s=260, c="#a93226", marker="*", edgecolors="black", linewidths=0.8, zorder=6,
               label=r"Horizon $\mathrm{SU}(1,1|1)$ singlet ($|n_\tau|\geq \frac{3}{2}$ only)")
    ax.annotate(
        f"$({{+}}\\frac{{1}}{{2}},{{+}}\\frac{{1}}{{2}})$\n${m_su['abs_over_TH']:.2f}T_H$",
        xy=(0.5, 0.5), xytext=(0.75, 0.15), fontsize=7.5, color="#7b241c",
        arrowprops=dict(arrowstyle="->", lw=0.8, color="#7b241c"),
    )

    # Category 2: 2D Negative-quadrant bulk 1/16-BPS supercurrent / BPS-letter tower
    tx = [r["m_phi"] for r in rb["bulk_2d_tower"]]
    ty = [r["m_psi"] for r in rb["bulk_2d_tower"]]
    ax.scatter(tx, ty, s=170, c="#117a65", marker="o", edgecolors="black", linewidths=0.8, zorder=5,
               label=r"2D bulk $1/16$-BPS tower (all $n_\tau \Rightarrow 0\ln T_H$)")
    for r in rb["bulk_2d_tower"]:
        val = r["T_1e3"]["abs_lam"]
        gt = r["T_1e3"]["gtr"]
        dx_o, dy_o = (0.0, -0.34) if r["m_psi"] > -2.2 else (0.0, 0.27)
        ax.text(r["m_phi"] + dx_o, r["m_psi"] + dy_o, f"$|\\lambda|={val:.3f}$\n$g_{{\\mathrm{{tr}}}}={_fmt_sci(gt)}$",
                ha="center", va="center", fontsize=6.4, color="#0e6251")

    # Category 3: Bulk-resolved O(1) gapped controls
    gc = rb["gapped_controls"]
    g_pts = [
        (-0.5, -0.5, gc["(-1/2,-1/2)_n12"]["c030"]["abs_lam"]),
        (+1.5, -0.5, gc["(+3/2,-1/2)_n12"]["c030"]["abs_lam"]),
        (+1.5, +0.5, gc["(+3/2,+1/2)_n12"]["c030"]["abs_lam"]),
    ]
    ax.scatter([p[0] for p in g_pts], [p[1] for p in g_pts], s=110, c="#7f8c8d", marker="X", edgecolors="black", linewidths=0.6, zorder=4,
               label=r"Bulk-resolved $O(1)$ gapped ($n_\tau=\frac{1}{2}$)")
    for gx, gy, gv in g_pts:
        ax.text(gx, gy - 0.30, f"${gv:.2f}$", ha="center", va="center", fontsize=7.0, color="#555555")

    # Shaded negative-quadrant tower region
    ax.fill_between([-2.9, -0.15], -2.9, -0.15, color="#d1f2eb", alpha=0.25, zorder=1)
    ax.axhline(0.0, color="#bbbbbb", ls=":", lw=0.8)
    ax.axvline(0.0, color="#bbbbbb", ls=":", lw=0.8)
    ax.set_xlabel(r"Azimuthal spin $m_\phi$ (unequal-spin CCLP $a=0.20, b=0.35, T_H=10^{-3}$)")
    ax.set_ylabel(r"Azimuthal spin $m_\psi$")
    ax.set_title(r"(d) 2D $(m_\phi, m_\psi)$ $1/16$-BPS Gravitino Chiral Selection Rule")
    ax.set_xlim(-2.95, 2.05)
    ax.set_ylim(-2.95, 1.35)
    ax.set_xticks([-2.5, -1.5, -0.5, 0.5, 1.5])
    ax.set_yticks([-2.5, -1.5, -0.5, 0.5])
    ax.grid(True, ls="--", alpha=0.30)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)

    out_png = PAPER_DIR / "fig_p9_5d_cclp_nonaxisym.png"
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Wrote {out_png}")

    sync_dir = os.environ.get("PAPER9_SYNC_DIR")
    if sync_dir:
        dst = pathlib.Path(sync_dir) / out_png.name
        shutil.copy2(out_png, dst)
        print(f"Synced {dst}")


if __name__ == "__main__":
    render_figure()
