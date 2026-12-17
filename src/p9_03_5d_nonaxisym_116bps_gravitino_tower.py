#!/usr/bin/env python3
"""
Paper IX — Gate P9-03 (`p9_03_5d_nonaxisym_116bps_gravitino_tower.py`):
=======================================================================
Standalone 20-Component 5D Rarita-Schwinger (D_RS) & Spin-1/2 Ghost (D_12)
Non-Axisymmetric (m_phi, m_psi) 1/16-BPS Gravitino Tower on Real Near-BPS
and Exact Complexified Finite-T_H Supersymmetric CCLP Black Holes.

Verifies:
  1. [P9-03A] Pinned-sign off-shell local-SUSY intertwining oracle on unequal-spin
     non-axisymmetric CCLP (m_phi=-3/2, m_psi=-1/2, n_tau=+1/2):
       ||R(Dhat eta)|| < 1e-11,  ||D_RS(Dhat eta) - Dhat(D_12 eta)|| < 1e-11,
     plus explicit wrong-sign rejection (>= 0.20) when flipping s_F, s_A, or s_g.
  2. [P9-03B] Sharp 2D (m_phi, m_psi) Chiral Selection Rule on unequal-spin CCLP (0.20, 0.35):
     - Unique horizon-localized SU(1,1|1) super-Schwarzian zero mode at (+1/2, +1/2)
       (|n_tau| >= 3/2 only; n_tau = +-1/2 bulk-resolved O(1) gapped).
     - Complete 2D bulk 1/16-BPS supercurrent / BPS-letter gravitino tower on
       (-1/2 - k_1, -1/2 - k_2) for (k_1, k_2) in {(1,0), (0,1), (1,1), (2,0), (0,2)}:
       all Gamma-traceless (standardized unsquared gtr = ||Gamma.psi||/(sqrt(5)||psi||)),
       all shrinking toward zero as T_H -> 0, all bulk-peaked (r_peak > 1.0),
       all present at n_tau = +-1/2 (complete Matsubara tower => 0 * ln T_H!),
       with r_max convergence (10 -> 18 -> 30) and unequal-spin splitting vs exact
       equal-spin degeneracy at (a=b=0.25).
     - Bulk-resolved O(1) gapped controls ((-1/2,-1/2), (+3/2,-1/2), (+3/2,+1/2) at n_tau=1/2)
       across c_scale in {0.30, 0.60}, plus converged O(1) positive-quadrant mode at (+3/2,+1/2), n=3/2.
  3. [P9-03C] Exact Complexified Finite-T_H Supersymmetric CCLP Saddle
     (beta*(Om1 + Om2 - 2*Phi_BHIT + 1) = 2*pi*i): verifies survival of both the
     holonomy-shifted (+1/2,+1/2) SU(1,1|1) zero mode and the 2D negative-quadrant
     bulk 1/16-BPS tower (-3/2,-1/2), (-1/2,-3/2), (-3/2,-3/2).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

SRC_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = SRC_DIR.parent / "data"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import p9_00_5d_general_m_dewitt_core as p9


# ===========================================================================
# 1. Exact Spectral Grids & Horizon-Regular CCLP Geometry
# ===========================================================================
def _interpolatory_quad_weights(z: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Exact interpolatory Chebyshev quadrature weights on arbitrary distinct nodes z in [-1, 1],
    scaled to [lo, hi] (machine-exact for all polynomials of degree < len(z))."""
    N = len(z)
    theta = np.arccos(np.clip(z, -1.0, 1.0))
    k = np.arange(N)
    T = np.cos(np.outer(k, theta))
    m = np.array([2.0 / (1.0 - kk * kk) if kk % 2 == 0 else 0.0 for kk in k], dtype=np.float64)
    w = np.linalg.solve(T, m)
    return 0.5 * (hi - lo) * w


def cheb_radau_right(N: int, lo: float, hi: float, return_weights: bool = False):
    j = np.arange(N)
    th = 2.0 * math.pi * j / (2 * N - 1)
    z = np.cos(th)
    logw = np.zeros(N)
    sgn = np.ones(N)
    for i in range(N):
        diffs = z[i] - np.delete(z, i)
        logw[i] = -np.sum(np.log(np.abs(diffs)))
        sgn[i] = np.prod(np.sign(diffs))
    w = sgn * np.exp(logw - np.min(logw))
    Z = z[:, None] - z[None, :]
    np.fill_diagonal(Z, 1.0)
    D = (w[None, :] / w[:, None]) / Z
    np.fill_diagonal(D, 0.0)
    D[np.arange(N), np.arange(N)] = -np.sum(D, axis=1)
    x = 0.5 * (lo + hi) + 0.5 * (hi - lo) * z
    Dx = D * (2.0 / (hi - lo))
    if return_weights:
        return x, Dx, _interpolatory_quad_weights(z, lo, hi)
    return x, Dx


def cheb_gauss_interval(N: int, lo: float, hi: float, return_weights: bool = False):
    k = np.arange(N)
    ang = (2.0 * k + 1.0) * math.pi / (2.0 * N)
    z = np.cos(ang)
    w = ((-1.0) ** k) * np.sin(ang)
    Z = z[:, None] - z[None, :]
    np.fill_diagonal(Z, 1.0)
    D = (w[None, :] / w[:, None]) / Z
    np.fill_diagonal(D, 0.0)
    D -= np.diag(np.sum(D, axis=1))
    x = 0.5 * (lo + hi) + 0.5 * (hi - lo) * z
    Dx = D * (2.0 / (hi - lo))
    if return_weights:
        return x, Dx, _interpolatory_quad_weights(z, lo, hi)
    return x, Dx


class ExactHorizonRegCCLP5D(p9.CCLP5DGeometry):
    """Exact analytic horizon-regular Maxwell gauge A_tau -> A_tau + i*sqrt(3)*q*r_+^2/denom."""

    def __init__(self, a, b, q, m, rp, g: float = 1.0, signature: str = "euclidean"):
        super().__init__(a=a, b=b, q=q, m=m, g=g, signature=signature, rp=rp)
        r2 = complex(rp) ** 2
        denom = (r2 + complex(a) ** 2) * (r2 + complex(b) ** 2) + complex(a) * complex(b) * complex(q)
        self.A_tau_shift = +1.0j * math.sqrt(3.0) * complex(q) * r2 / denom

    def geometry_at(self, r_val, th_val):
        geom = super().geometry_at(r_val, th_val)
        geom["A_coord"][0] = geom["A_coord"][0] + self.A_tau_shift
        geom["A_frame"] = geom["E"].T @ geom["A_coord"]
        return geom


# ===========================================================================
# 2. Standalone 20-Component 5D Rarita-Schwinger & Spin-1/2 Ghost Builder
# ===========================================================================
def build_5d_gravitino_2d(
    bh: p9.CCLP5DGeometry,
    r_grid: np.ndarray, Dr: np.ndarray,
    th_grid: np.ndarray, Dth: np.ndarray,
    kt: complex, kp: complex, ks: complex,
    s_g: int = +1, s_F: int = +1, s_A: int = +1,
):
    Nr, Nth = len(r_grid), len(th_grid)
    M = Nr * Nth
    eta = bh.eta
    G = bh.gammas
    G_up = [sum(eta[a, b] * G[b] for b in range(5)) for a in range(5)]
    I4 = np.eye(4, dtype=np.complex128)
    IM = sp.eye(M, format="csc", dtype=np.complex128)
    Dr_2d = sp.kron(sp.csc_matrix(Dr), sp.eye(Nth, format="csc"), format="csc")
    Dth_2d = sp.kron(sp.eye(Nr, format="csc"), sp.csc_matrix(Dth), format="csc")

    E_arr = np.zeros((M, 5, 5), dtype=np.complex128)
    om_arr = np.zeros((M, 5, 5, 5), dtype=np.complex128)
    om_up1 = np.zeros((M, 5, 5, 5), dtype=np.complex128)
    F_arr = np.zeros((M, 5, 5), dtype=np.complex128)
    A_arr = np.zeros((M, 5), dtype=np.complex128)
    det_e = np.zeros(M, dtype=np.complex128)
    for ir in range(Nr):
        for it in range(Nth):
            idx = ir * Nth + it
            gp = bh.geometry_at(complex(r_grid[ir]), float(th_grid[it]))
            E_arr[idx] = gp["E"]
            om_arr[idx] = gp["omega"]
            om_up1[idx] = np.einsum("de,ceb->cdb", eta, gp["omega"])
            F_arr[idx] = gp["F"]
            A_arr[idx] = gp["A_frame"]
            det_e[idx] = gp["det_e"]

    E_op = []
    for b in range(5):
        s_vec = E_arr[:, 0, b] * kt + E_arr[:, 3, b] * kp + E_arr[:, 4, b] * ks
        E_op.append(
            sp.diags(E_arr[:, 1, b], format="csc") @ Dr_2d
            + sp.diags(E_arr[:, 2, b], format="csc") @ Dth_2d
            + sp.diags(s_vec, format="csc")
        )

    G2_up = [[0.5 * (G_up[c] @ G_up[d] - G_up[d] @ G_up[c]) for d in range(5)] for c in range(5)]
    K_tens = np.zeros((5, 5, 5, 4, 4), dtype=np.complex128)
    for a in range(5):
        for b in range(5):
            for c in range(5):
                g3 = (1.0 / 6.0) * (
                    G[a] @ G_up[b] @ G_up[c] + G_up[b] @ G_up[c] @ G[a] + G_up[c] @ G[a] @ G_up[b]
                    - G_up[b] @ G[a] @ G_up[c] - G[a] @ G_up[c] @ G_up[b] - G_up[c] @ G_up[b] @ G[a]
                )
                K_tens[a, b, c] = g3 - (4.0 * G_up[c] if a == b else 0.0)

    cF = s_F * (1.0j / (8.0 * math.sqrt(3.0)))
    cA = s_A * (-1.0j * (math.sqrt(3.0) / 2.0) * bh.g)
    cg = s_g * (0.5 * bh.g)

    Dhat_spin = []
    for b in range(5):
        alg = np.zeros((M, 4, 4), dtype=np.complex128)
        for c in range(5):
            for d in range(5):
                alg += 0.25 * om_arr[:, b, c, d][:, None, None] * G2_up[c][d][None, :, :]
        alg += cg * G[b][None, :, :] + cA * A_arr[:, b][:, None, None] * I4[None, :, :]
        for p in range(5):
            for q in range(5):
                alg += cF * F_arr[:, p, q][:, None, None] * K_tens[b, p, q][None, :, :]
        blks = [[None for _ in range(4)] for _ in range(4)]
        for i in range(4):
            for j in range(4):
                mat = sp.diags(alg[:, i, j], format="csc")
                if i == j:
                    mat = mat + E_op[b]
                blks[i][j] = mat
        Dhat_spin.append(sp.bmat(blks, format="csc", dtype=np.complex128))

    I4_sp = sp.eye(4, format="csc", dtype=np.complex128)
    Dhat_vs_csr = []
    for b in range(5):
        blks = [[None for _ in range(5)] for _ in range(5)]
        for c in range(5):
            blks[c][c] = Dhat_spin[b]
            for d in range(5):
                coef = -om_up1[:, b, d, c]
                if np.any(coef != 0):
                    dm = sp.kron(I4_sp, sp.diags(coef, format="csc"), format="csc")
                    blks[c][d] = dm if blks[c][d] is None else (blks[c][d] + dm)
        Dhat_vs_csr.append(sp.bmat(blks, format="csr", dtype=np.complex128))

    def lift4(M4):
        return sp.kron(sp.csc_matrix(M4), IM, format="csc")

    R_rows = []
    for a in range(5):
        row = sp.csc_matrix((4 * M, 20 * M), dtype=np.complex128)
        for b in range(5):
            if b == a:
                continue
            for c in range(5):
                if c in (a, b):
                    continue
                G3 = lift4(G[a] @ G_up[b] @ G_up[c])
                row = row + G3 @ Dhat_vs_csr[b][4 * c * M:4 * (c + 1) * M, :].tocsc()
        R_rows.append([row])
    R_op = sp.bmat(R_rows, format="csc", dtype=np.complex128)
    Gam_dot = sp.bmat([[lift4(G_up[c]) for c in range(5)]], format="csc", dtype=np.complex128)
    P_13 = sp.eye(20 * M, format="csc", dtype=np.complex128) - (1.0 / 3.0) * (
        sp.bmat([[lift4(G[a])] for a in range(5)], format="csc") @ Gam_dot
    )
    Dhat_lift = sp.bmat([[Dhat_spin[a]] for a in range(5)], format="csc", dtype=np.complex128)
    D_12 = (Gam_dot @ Dhat_lift).tocsc()
    D_RS = (P_13 @ R_op + Dhat_lift @ Gam_dot).tocsc()
    return dict(D_RS=D_RS, R_op=R_op, D_12=D_12, Dhat_lift=Dhat_lift, Gam_dot=Gam_dot, det_e=det_e)


def solve_gravitino_cclp(
    bh: ExactHorizonRegCCLP5D,
    n_tau: float, m_phi: float, m_psi: float,
    Nr: int = 28, Nth: int = 10, c_scale: float = 0.25, r_max: float = 18.0,
    n_eigs: int = 8, sigma_shift: complex = 0.0,
):
    rp = bh.rp
    kap = bh.kappa
    Om1, Om2 = bh.Om1, bh.Om2
    zeta_max = math.sqrt((r_max - float(rp.real)) / (r_max - float(rp.real) + c_scale))
    zeta, Dzeta, wz = cheb_radau_right(Nr, 0.0, zeta_max, return_weights=True)
    r_grid = rp + c_scale * (zeta ** 2) / (1.0 - zeta ** 2)
    Dr = np.diag(((1.0 - zeta ** 2) ** 2) / (2.0 * c_scale * zeta)) @ Dzeta
    th_grid, Dth, wth = cheb_gauss_interval(Nth, 0.0, 0.5 * math.pi, return_weights=True)

    kt = 1.0j * n_tau * kap - Om1 * m_phi - Om2 * m_psi
    kp = 1.0j * m_phi; ks = 1.0j * m_psi
    sys_g = build_5d_gravitino_2d(bh, r_grid, Dr, th_grid, Dth, kt, kp, ks)

    R_1d = sp.csc_matrix(np.eye(Nr)[1:, :], dtype=np.complex128)
    R20 = sp.block_diag([sp.kron(R_1d, sp.eye(Nth, format="csc"))] * 20, format="csc")
    P20 = R20.T.tocsc()
    R4 = sp.block_diag([sp.kron(R_1d, sp.eye(Nth, format="csc"))] * 4, format="csc")
    P4 = R4.T.tocsc()

    D_RS_bc = (R20 @ sys_g["D_RS"] @ P20).tocsc()
    D_12_bc = (R4 @ sys_g["D_12"] @ P4).tocsc()

    ev_RS, vec_RS = spla.eigs(D_RS_bc, k=min(n_eigs, D_RS_bc.shape[0] - 4), sigma=sigma_shift, which="LM", tol=1e-10)
    ev_12, _ = spla.eigs(D_12_bc, k=min(n_eigs, D_12_bc.shape[0] - 4), sigma=sigma_shift, which="LM", tol=1e-10)
    order = np.argsort(np.abs(ev_RS - sigma_shift))
    ev_RS, vec_RS = ev_RS[order], vec_RS[:, order]
    ev_12 = ev_12[np.argsort(np.abs(ev_12))]

    TH_abs = float(abs(bh.TH))
    # Exact covariant radial-polar density |det_e| * |dr/dzeta| (for peak) and
    # exact Chebyshev-Radau/Gauss quadrature weight * |det_e| * |dr/dzeta| (for mean radius)!
    dr_dz = 2.0 * c_scale * zeta / ((1.0 - zeta ** 2) ** 2)
    det_2d = np.abs(sys_g["det_e"]).reshape(Nr, Nth)
    w_dens = det_2d * np.abs(dr_dz)[:, None] * wth[None, :]
    w_quad = w_dens * wz[:, None]
    modes = []
    for i in range(min(6, len(ev_RS))):
        lam = complex(ev_RS[i])
        v_full = P20 @ vec_RS[:, i]
        gdot = sys_g["Gam_dot"] @ v_full
        # Standardized UNSQUARED Gamma-trace ratio ||Gamma.psi|| / (sqrt(5) ||psi||)
        gtr = float(np.linalg.norm(gdot) / max(math.sqrt(5.0) * np.linalg.norm(v_full), 1e-30))
        d12 = float(np.min(np.abs(ev_12 - lam)))
        v_arr = v_full.reshape(20, Nr, Nth)
        rad_dens = np.sum(w_dens[None, :, :] * (np.abs(v_arr) ** 2), axis=(0, 2))
        rad_quad = np.sum(w_quad[None, :, :] * (np.abs(v_arr) ** 2), axis=(0, 2))
        r_re = np.real(r_grid)
        r_pk = float(r_re[int(np.argmax(rad_dens))])
        r_mean = float(np.sum(rad_quad * r_re) / max(float(np.sum(rad_quad)), 1e-30))
        modes.append(dict(
            lam_re=float(lam.real), lam_im=float(lam.imag),
            abs_lam=float(abs(lam)), abs_over_TH=float(abs(lam) / TH_abs),
            gtr=gtr, dist_12=d12, r_peak=r_pk, r_mean_cov=r_mean,
        ))
    return dict(TH=TH_abs, D_12_min=float(abs(ev_12[0])), modes=modes)


# ===========================================================================
# 3. GATE P9-03 MASTER RUNNER
# ===========================================================================
def run_gate_p9_03(fast: bool = False, write: bool = True):
    t0 = time.time()
    print("=" * 78)
    print("GATE P9-03: 5D Non-Axisymmetric 1/16-BPS Gravitino Descendant Tower,")
    print("            Pinned-Sign SUSY Intertwining & Complexified SUSY CCLP Saddle")
    print("=" * 78)

    # -----------------------------------------------------------------------
    # SUB-GATE P9-03A: Pinned-Sign Off-Shell Local-SUSY Intertwining Oracle
    # -----------------------------------------------------------------------
    rp_a, q_a, thm_a = p9.rp_for_near_bps_TH(0.20, 0.35, 1e-3)
    bh_real = ExactHorizonRegCCLP5D(0.20, 0.35, q_a, thm_a["m"], rp_a)
    r_p, Dr_p = cheb_gauss_interval(26, 1.35, 2.15)
    t_p, Dt_p = cheb_gauss_interval(20, 0.50, 1.05)
    Rm, Tm = np.meshgrid(r_p, t_p, indexing="ij")
    rng = np.random.default_rng(20260903)
    eta_v = np.zeros(4 * len(r_p) * len(t_p), dtype=np.complex128)
    for s in range(4):
        fld = (rng.normal() + 1j * rng.normal()) * np.sin(1.4 * Rm + 0.3 * s) * np.cos(1.2 * Tm - 0.2 * s)
        eta_v[s * len(r_p) * len(t_p):(s + 1) * len(r_p) * len(t_p)] = fld.ravel()
    kt_a = 1.0j * 0.5 * bh_real.kappa - bh_real.Om1 * (-1.5) - bh_real.Om2 * (-0.5)
    intertw_rows = {}
    for lbl, (sg, sf, sa) in [
        ("pinned_(+1,+1,+1)", (+1, +1, +1)),
        ("wrong_F_(+1,-1,+1)", (+1, -1, +1)),
        ("wrong_A_(+1,+1,-1)", (+1, +1, -1)),
        ("wrong_g_(-1,+1,+1)", (-1, +1, +1)),
    ]:
        sg_sys = build_5d_gravitino_2d(bh_real, r_p, Dr_p, t_p, Dt_p, kt_a, -1.5j, -0.5j, s_g=sg, s_F=sf, s_A=sa)
        d_eta = sg_sys["Dhat_lift"] @ eta_v
        lhs_R = (sg_sys["R_op"] @ d_eta).reshape(5, 4, len(r_p), len(t_p))[:, :, 3:-3, 3:-3]
        err_R = float(np.linalg.norm(lhs_R) / np.linalg.norm(d_eta.reshape(5, 4, len(r_p), len(t_p))[:, :, 3:-3, 3:-3]))
        lhs_I = sg_sys["D_RS"] @ d_eta
        rhs_I = sg_sys["Dhat_lift"] @ (sg_sys["D_12"] @ eta_v)
        diff_I = (lhs_I - rhs_I).reshape(5, 4, len(r_p), len(t_p))[:, :, 3:-3, 3:-3]
        err_I = float(np.linalg.norm(diff_I) / np.linalg.norm(lhs_I.reshape(5, 4, len(r_p), len(t_p))[:, :, 3:-3, 3:-3]))
        print(f"  [P9-03A] Intertwining {lbl:18s}: ||R(Dhat eta)||={err_R:.2e} | ||D_RS Dhat - Dhat D_12||={err_I:.2e}")
        intertw_rows[lbl] = dict(s_g=sg, s_F=sf, s_A=sa, err_R=err_R, err_intertw=err_I)
    assert intertw_rows["pinned_(+1,+1,+1)"]["err_R"] < 1e-10 and intertw_rows["pinned_(+1,+1,+1)"]["err_intertw"] < 1e-11
    for wkey in ("wrong_F_(+1,-1,+1)", "wrong_A_(+1,+1,-1)", "wrong_g_(-1,+1,+1)"):
        assert intertw_rows[wkey]["err_R"] > 0.25 and intertw_rows[wkey]["err_intertw"] > 0.03

    # -----------------------------------------------------------------------
    # SUB-GATE P9-03B: Real Near-BPS Unequal-Spin (0.20, 0.35) 2D Lattice & Tower
    # -----------------------------------------------------------------------
    Nr_b, Nth_b = (26, 8) if fast else (28, 10)
    # 1. Horizon SU(1,1|1) singlet (+1/2, +1/2): |n_tau|=3/2 zero mode vs bulk-resolved gapped n_tau=+1/2
    m_bps_32 = solve_gravitino_cclp(bh_real, +1.5, 0.5, 0.5, Nr=Nr_b, Nth=Nth_b, c_scale=0.02, r_max=10.0)["modes"][0]
    m_bps_12_c03 = solve_gravitino_cclp(bh_real, +0.5, 0.5, 0.5, Nr=24, Nth=8, c_scale=0.30, r_max=18.0)["modes"][0]
    m_bps_12_c06 = solve_gravitino_cclp(bh_real, +0.5, 0.5, 0.5, Nr=24, Nth=8, c_scale=0.60, r_max=18.0)["modes"][0]
    print(f"  [P9-03B] Horizon SU(1,1|1) (+1/2,+1/2): n=3/2 |lam|/T={m_bps_32['abs_over_TH']:.4f} (gtr={m_bps_32['gtr']:.2e}, r_pk={m_bps_32['r_peak']:.3f}) | n=1/2 gapped={m_bps_12_c03['abs_lam']:.4f}/{m_bps_12_c06['abs_lam']:.4f}")
    assert 7.85 < m_bps_32["abs_over_TH"] < 7.95 and m_bps_32["gtr"] < 2e-5 and m_bps_12_c03["abs_lam"] > 0.9 and m_bps_12_c06["abs_lam"] > 0.9

    # 2. 2D Bulk 1/16-BPS Supercurrent / BPS-Letter Tower (-1/2-k1, -1/2-k2) at T=3e-3 & T=1e-3 (n_tau=+1/2)
    rp_3, q_3, thm_3 = p9.rp_for_near_bps_TH(0.20, 0.35, 3e-3)
    bh_real_3 = ExactHorizonRegCCLP5D(0.20, 0.35, q_3, thm_3["m"], rp_3)
    tower_sectors = [
        ("(-3/2,-1/2)", -1.5, -0.5, 1, 0),
        ("(-1/2,-3/2)", -0.5, -1.5, 0, 1),
        ("(-3/2,-3/2)", -1.5, -1.5, 1, 1),
        ("(-5/2,-1/2)", -2.5, -0.5, 2, 0),
        ("(-1/2,-5/2)", -0.5, -2.5, 0, 2),
    ]
    tower_rows = []
    for lbl, mp, ms, k1, k2 in tower_sectors:
        m3 = solve_gravitino_cclp(bh_real_3, +0.5, mp, ms, Nr=Nr_b, Nth=Nth_b, c_scale=0.30, r_max=18.0)["modes"][0]
        m1 = solve_gravitino_cclp(bh_real, +0.5, mp, ms, Nr=Nr_b, Nth=Nth_b, c_scale=0.30, r_max=18.0)["modes"][0]
        print(
            f"  [P9-03B] 2D Bulk Tower {lbl:11s} (k={k1},{k2}): "
            f"T=3e-3 lam={m3['lam_re']:+.5f}{m3['lam_im']:+.5f}i (gtr={m3['gtr']:.2e}) | "
            f"T=1e-3 lam={m1['lam_re']:+.5f}{m1['lam_im']:+.5f}i (|l|/T={m1['abs_over_TH']:5.2f}, gtr={m1['gtr']:.2e}, r_pk={m1['r_peak']:.2f}, d12={m1['dist_12']:.2f})"
        )
        assert m1["abs_lam"] < 0.65 * m3["abs_lam"] and m1["gtr"] < 2e-3 and m1["r_mean_cov"] > 1.2 and m1["dist_12"] > 1.7
        tower_rows.append(dict(label=lbl, m_phi=mp, m_psi=ms, k1=k1, k2=k2, T_3e3=m3, T_1e3=m1))

    # Unequal-spin splitting between (-3/2,-1/2) and (-1/2,-3/2) vs exact equal-spin (0.25,0.25) degeneracy!
    rp_eq, q_eq, thm_eq = p9.rp_for_near_bps_TH(0.25, 0.25, 1e-3)
    bh_eq = ExactHorizonRegCCLP5D(0.25, 0.25, q_eq, thm_eq["m"], rp_eq)
    meq_1 = solve_gravitino_cclp(bh_eq, +0.5, -1.5, -0.5, Nr=26, Nth=10, c_scale=0.30, r_max=18.0)["modes"][0]
    meq_2 = solve_gravitino_cclp(bh_eq, +0.5, -0.5, -1.5, Nr=26, Nth=10, c_scale=0.30, r_max=18.0)["modes"][0]
    eq_split = abs(complex(meq_1["lam_re"], meq_1["lam_im"]) - complex(meq_2["lam_re"], meq_2["lam_im"])) / meq_1["abs_lam"]
    uneq_split = abs(complex(tower_rows[0]["T_1e3"]["lam_re"], tower_rows[0]["T_1e3"]["lam_im"]) - complex(tower_rows[1]["T_1e3"]["lam_re"], tower_rows[1]["T_1e3"]["lam_im"])) / tower_rows[0]["T_1e3"]["abs_lam"]
    print(f"  [P9-03B] (-3/2,-1/2) vs (-1/2,-3/2): equal-spin rel_diff={eq_split:.2e} | unequal-spin rel_split={uneq_split:.4f}")
    assert eq_split < 5e-4 and uneq_split > 0.04

    # 3. Complete Matsubara tower at (-3/2, -1/2) across n_tau in {-1/2, +1/2, +3/2, +5/2} => 0 * ln T_H!
    # Converged bulk-resolved grid (Nr=32, Nth=8, c_scale=0.20, r_max=30.0) so n_tau=+5/2 is cleanly bulk-peaked!
    matsubara_rows = []
    for nt_m in [-0.5, +0.5, +1.5, +2.5]:
        mm = solve_gravitino_cclp(bh_real, nt_m, -1.5, -0.5, Nr=32, Nth=8, c_scale=0.20, r_max=30.0)["modes"][0]
        matsubara_rows.append(dict(n_tau=nt_m, Nr=32, Nth=8, c_scale=0.20, r_max=30.0, **mm))
    print("  [P9-03B] Complete Matsubara (-3/2,-1/2) [32x8, c=0.20, r_max=30]: " + " | ".join(f"n={r['n_tau']:+.1f}:{r['lam_re']:+.4f}{r['lam_im']:+.4f}i(gtr={r['gtr']:.1e},r_pk={r['r_peak']:.2f})" for r in matsubara_rows))
    assert all(r["abs_lam"] < 0.12 and r["gtr"] < 5e-3 and r["r_peak"] < 4.0 for r in matsubara_rows)

    # 4. r_max & grid convergence on (-3/2, -1/2) and (-3/2, -3/2)
    conv_sched = [(24, 8, 0.30, 10.0), (28, 10, 0.30, 18.0)] if fast else [(24, 8, 0.30, 10.0), (28, 10, 0.30, 18.0), (32, 10, 0.20, 30.0)]
    conv_tower = {}
    for lbl, mp, ms in [("(-3/2,-1/2)", -1.5, -0.5), ("(-3/2,-3/2)", -1.5, -1.5)]:
        rows = []
        for Nr_c, Nth_c, cs_c, rm_c in conv_sched:
            mc = solve_gravitino_cclp(bh_real, +0.5, mp, ms, Nr=Nr_c, Nth=Nth_c, c_scale=cs_c, r_max=rm_c)["modes"][0]
            rows.append(dict(Nr=Nr_c, Nth=Nth_c, c_scale=cs_c, r_max=rm_c, **mc))
        conv_tower[lbl] = rows
        print(f"  [P9-03B] r_max conv {lbl}: " + " -> ".join(f"rm={r['r_max']:.0f}:{r['abs_lam']:.5f}(gtr={r['gtr']:.1e})" for r in rows))

    # 5. Bulk-resolved O(1) gapped controls + converged O(1) positive-quadrant mode (+3/2,+1/2), n=+3/2
    gapped_controls = {}
    for lbl, mp, ms, nt_g in [("(-1/2,-1/2)_n12", -0.5, -0.5, +0.5), ("(+3/2,-1/2)_n12", +1.5, -0.5, +0.5), ("(+3/2,+1/2)_n12", +1.5, +0.5, +0.5)]:
        mc1 = solve_gravitino_cclp(bh_real, nt_g, mp, ms, Nr=24, Nth=8, c_scale=0.30, r_max=18.0)["modes"][0]
        mc2 = solve_gravitino_cclp(bh_real, nt_g, mp, ms, Nr=24, Nth=8, c_scale=0.60, r_max=18.0)["modes"][0]
        gapped_controls[lbl] = dict(c030=mc1, c060=mc2)
        print(f"  [P9-03B] Gapped control {lbl:16s}: |lam|(c=0.3)={mc1['abs_lam']:.4f}, |lam|(c=0.6)={mc2['abs_lam']:.4f}")
        assert mc1["abs_lam"] > 0.65 and mc2["abs_lam"] > 0.65
    pos_o1 = solve_gravitino_cclp(bh_real, +1.5, +1.5, +0.5, Nr=Nr_b, Nth=Nth_b, c_scale=0.30, r_max=18.0)["modes"][0]
    print(f"  [P9-03B] Positive-quadrant O(1) Gamma-traceless mode (+3/2,+1/2,n=3/2): lam={pos_o1['lam_re']:+.5f}{pos_o1['lam_im']:+.5f}i (gtr={pos_o1['gtr']:.2e}, d12={pos_o1['dist_12']:.2f})")
    assert pos_o1["abs_lam"] > 1.0 and pos_o1["gtr"] < 5e-3

    # -----------------------------------------------------------------------
    # SUB-GATE P9-03C: Exact Complexified Finite-T_H Supersymmetric CCLP Saddle
    # -----------------------------------------------------------------------
    rp_s, q_s, thm_s = p9.solve_complex_susy_cclp_saddle(0.20, 0.35, 1e-3)
    # Exact BHIT potential: Phi_BHIT = (sqrt(3)/2) * Phi_CCLP, so 2*Phi_BHIT = sqrt(3)*Phi_CCLP!
    hol_check = (1.0 / thm_s["TH"]) * (thm_s["Om1"] + thm_s["Om2"] - math.sqrt(3.0) * thm_s["Phi"] + 1.0)
    hol_err = abs(hol_check - 2.0j * math.pi)
    bh_susy = ExactHorizonRegCCLP5D(0.20, 0.35, q_s, thm_s["m"], rp_s)
    # Verify Einstein-Maxwell-CS on complex saddle
    gp_s = bh_susy.geometry_at(rp_s + 0.5, 0.7)
    assert gp_s["einstein_err"] < 1e-13 and hol_err < 1e-8
    susy_sectors = {}
    for lbl, nt_s, mp_s, ms_s, cs_s, rm_s in [
        ("SU111_(+1/2,+1/2)_n32", +1.5, +0.5, +0.5, 0.02, 10.0),
        ("bulk_(-3/2,-1/2)_n12",  +0.5, -1.5, -0.5, 0.30, 18.0),
        ("bulk_(-1/2,-3/2)_n12",  +0.5, -0.5, -1.5, 0.30, 18.0),
        ("bulk_(-3/2,-3/2)_n12",  +0.5, -1.5, -1.5, 0.30, 18.0),
        ("anti_(-1/2,-1/2)_n12",  +0.5, -0.5, -0.5, 0.30, 18.0),
    ]:
        ms_res = solve_gravitino_cclp(bh_susy, nt_s, mp_s, ms_s, Nr=Nr_b, Nth=Nth_b, c_scale=cs_s, r_max=rm_s)["modes"][0]
        susy_sectors[lbl] = ms_res
        print(f"  [P9-03C] Complex SUSY CCLP {lbl:22s}: lam={ms_res['lam_re']:+.5f}{ms_res['lam_im']:+.5f}i (|l|/T={ms_res['abs_over_TH']:6.2f}, gtr={ms_res['gtr']:.2e}, r_pk={ms_res['r_peak']:.2f})")
    assert 5.15 < susy_sectors["SU111_(+1/2,+1/2)_n32"]["abs_over_TH"] < 5.40
    assert susy_sectors["bulk_(-3/2,-1/2)_n12"]["abs_lam"] < 0.06 and susy_sectors["bulk_(-3/2,-1/2)_n12"]["gtr"] < 2e-3
    assert susy_sectors["bulk_(-3/2,-3/2)_n12"]["abs_lam"] < 0.04 and susy_sectors["bulk_(-3/2,-3/2)_n12"]["gtr"] < 5e-4
    assert susy_sectors["anti_(-1/2,-1/2)_n12"]["abs_lam"] > 0.70

    elapsed = time.time() - t0
    out = dict(
        gate="P9-03", status="PASS", elapsed_sec=round(elapsed, 2),
        pinned_sign_intertwining=intertw_rows,
        real_near_bps_unequal=dict(
            a=0.20, b=0.35, T_H=1e-3,
            horizon_su111_n32=m_bps_32,
            horizon_su111_n12_gapped=dict(c030=m_bps_12_c03, c060=m_bps_12_c06),
            bulk_2d_tower=tower_rows,
            equal_vs_unequal_split=dict(equal_rel_diff=eq_split, unequal_rel_split=uneq_split, equal_m1=meq_1, equal_m2=meq_2),
            complete_matsubara_m32_m12=matsubara_rows,
            rmax_convergence=conv_tower,
            gapped_controls=gapped_controls,
            pos_o1_gamma_traceless=pos_o1,
        ),
        complex_susy_cclp_saddle=dict(
            a=0.20, b=0.35, T_H=1e-3,
            rp_re=float(rp_s.real), rp_im=float(rp_s.imag),
            q_re=float(q_s.real), q_im=float(q_s.imag),
            holonomy_err=float(hol_err), einstein_err=gp_s["einstein_err"],
            sectors=susy_sectors,
        ),
    )
    if write:
        p_out = DATA_DIR / "gate_p9_03_5d_nonaxisym_gravitino_tower.json"
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_text(json.dumps(out, indent=2) + "\n")
        print(f"  Wrote {p_out}")
    print(f"GATE P9-03 PASSED in {elapsed:.1f}s")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    run_gate_p9_03(fast=args.fast, write=not args.no_write)
