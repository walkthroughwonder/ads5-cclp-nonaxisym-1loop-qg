#!/usr/bin/env python3
"""
Paper IX — Gate P9-01 (`p9_01_5d_cs_chiral_splitting_and_1d_ode.py`):
======================================================================
100% Zero-Shared-Code 3-Component Chiral 1D Radial ODE on Static 5D RN-AdS5,
Chern-Simons Chiral SU(2)_L x SU(2)_R Zero-Mode Splitting Law (Theorem 1),
Spherically Symmetric (a=b=0) Chiral Chern-Simons PT-Breaking Exceptional Point,
and Equal- vs. Unequal-Spin Rotational Lifting of 1/16-BPS CCLP `m2,3`.

CRITICAL DESIGN (Zero-Shared-Code 1D Benchmark):
  All 1D radial ODE functions (Section 1) are 100% self-contained — they do NOT
  call any geometry, operator, or basis routine from `p9_00_5d_general_m_dewitt_core.py`.
  `p9_00` is imported ONLY inside the 2D PDE cross-validation and rotating-CCLP sections.

Physics discovered and verified:
  1. On static, spherically symmetric 5D RN-AdS5 (a=b=0), the SU(2)_R (chi=+1) and
     SU(2)_L (chi=-1) rotational sectors reduce exactly to a closed 3-component 1D ODE
     on (h_04, h_14, a_4) whose sole chiral dependence is the Chern-Simons mass shift
       Delta m_CS^2(r; chi) = +8 * chi * k_CS * q / r^4.
  2. Exact zero-parameter Theorem 1:
       lim_{T_H -> 0} lambda_{SU(2)_{L,R}}^{(n_tau=1)} / T_H = 16*pi^2 * I_{L,R}(r_*) / (S_* * r_*^2)
     giving 10.75x chiral splitting at r_*=0.80 (54.1553 vs 582.2626) and 22.18x at r_*=0.60.
  3. Because chi=-1 produces a tachyonic -8q/r^4 CS mass shift on a_4, the steep SU(2)_L
     rotational zero mode collides with the lowest j_L=1 bulk mode at a genuine, R_xi-invariant,
     spherically symmetric (a=b=0) chiral PT-breaking exceptional point T_EP^CS ~ 3.14e-4
     (bracketed, R^2 > 0.9999 two-sided sqrt fit, diverging K_P^cov, overlap -> 0.99+,
     5-corner R_xi invariance < 2e-4, exact K_cov ghost gap).
  4. This collided SU(2)_L triplet IS Paper IV's complex pair `m2,3`: strictly degenerate across
     (0,0) = (+1,-1) = (-1,+1) on equal-spin CCLP (0.25,0.25), and asymmetrically split by
     SU(2)_L -> U(1)_L breaking on unequal-spin CCLP (0.20,0.35).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
import numpy as np
import scipy.linalg as la
import scipy.sparse.linalg as spla
from scipy.optimize import brentq

SRC_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = SRC_DIR.parent / "data"


# ===========================================================================
# 1. 100% ZERO-SHARED-CODE 3-COMPONENT CHIRAL 1D RADIAL ODE ON STATIC RN-AdS5
# ===========================================================================
def _cheb_lobatto_1d(N: int, lo: float, hi: float):
    j = np.arange(N)
    z = np.cos(math.pi * j / (N - 1))
    c = np.ones(N); c[0] = 2.0; c[-1] = 2.0
    c = c * ((-1.0) ** j)
    diff = z[:, None] - z[None, :]
    np.fill_diagonal(diff, 1.0)
    D = (c[:, None] / c[None, :]) / diff
    np.fill_diagonal(D, 0.0)
    D -= np.diag(np.sum(D, axis=1))
    r = 0.5 * (lo + hi) + 0.5 * (hi - lo) * z
    return r, D * (2.0 / (hi - lo))


def _cheb_folded_1d(Ny: int):
    N = 2 * Ny + 1
    j = np.arange(N + 1)
    z = np.cos(math.pi * j / N)
    c = np.ones(N + 1); c[0] = 2.0; c[-1] = 2.0
    c = c * ((-1.0) ** j)
    diff = z[:, None] - z[None, :]
    np.fill_diagonal(diff, 1.0)
    D = (c[:, None] / c[None, :]) / diff
    np.fill_diagonal(D, 0.0)
    D -= np.diag(np.sum(D, axis=1))
    D2 = D @ D
    idx_p = np.arange(Ny, 0, -1)
    idx_m = N - idx_p
    y = z[idx_p]
    D1e = D[np.ix_(idx_p, idx_p)] + D[np.ix_(idx_p, idx_m)]
    D2e = D2[np.ix_(idx_p, idx_p)] + D2[np.ix_(idx_p, idx_m)]
    D1o = D[np.ix_(idx_p, idx_p)] - D[np.ix_(idx_p, idx_m)]
    D2o = D2[np.ix_(idx_p, idx_p)] - D2[np.ix_(idx_p, idx_m)]
    # Clenshaw-Curtis weights on folded half-interval (0, 1)
    th = math.pi * j / N
    w = np.zeros(N + 1)
    ii = np.arange(1, N)
    v = np.ones(len(ii))
    for k in range(1, (N - 1) // 2 + 1):
        v -= 2.0 * np.cos(2.0 * k * th[ii]) / (4.0 * k * k - 1.0)
    w[ii] = 2.0 * v / N
    w[0] = w[N] = 1.0 / (N * N)
    wy = w[idx_p]
    return y, D1e, D2e, D1o, D2o, wy


def rn5d_static_thermo(r_star: float, T_target: float, g: float = 1.0):
    """Exact static 5D RN-AdS5 horizon parameters & chiral moments of inertia I_R, I_L."""
    q_star = (r_star ** 2) * math.sqrt(1.0 + 2.0 * g * g * r_star * r_star)
    m_star = (r_star ** 4 * (1.0 + g * g * r_star ** 2) + q_star ** 2) / (2.0 * r_star ** 2)
    S_star = 0.5 * (math.pi ** 2) * (r_star ** 3)
    om_diag = (1.0 + g * g * r_star ** 2) / (r_star ** 2)
    om_off = q_star / (r_star ** 4)
    j_diag = 0.5 * math.pi * m_star
    j_off = 0.25 * math.pi * q_star
    I_R = (j_diag + j_off) / (om_diag + om_off)
    I_L = (j_diag - j_off) / (om_diag - om_off)
    I_0 = j_diag / om_diag
    slope_R = 16.0 * (math.pi ** 2) * I_R / (S_star * r_star ** 2)
    slope_L = 16.0 * (math.pi ** 2) * I_L / (S_star * r_star ** 2)
    slope_0 = 16.0 * (math.pi ** 2) * I_0 / (S_star * r_star ** 2)

    def TH_of(rp):
        rp2 = rp * rp
        return (rp2 * rp2 * (1.0 + 2.0 * g * g * rp2) - q_star * q_star) / (2.0 * math.pi * (rp ** 5))

    dr_hi = 1e-4
    while TH_of(r_star + dr_hi) < T_target:
        dr_hi *= 2.0
    dr = brentq(lambda u: TH_of(r_star + u) - T_target, 1e-13, dr_hi, xtol=1e-15, rtol=1e-15)
    rp = r_star + dr
    return dict(
        r_star=r_star, rp=rp, q_star=q_star, m_star=m_star, TH=TH_of(rp), S_star=S_star,
        I_R=I_R, I_L=I_L, I_0=I_0, I_ratio=I_L / I_R,
        slope_R=slope_R, slope_L=slope_L, slope_0=slope_0,
    )


def rn5d_chiral_1d_patch_oracles(rp: float, q: float, TH: float, chi: int = +1, k_cs: float = 1.0, xi_g: float = 0.4, g: float = 1.0):
    """Verify exact 1D algebraic gauge identities OG=0, BO=0, BO_cov = xi_g * K_cov * B on a smooth patch."""
    r, Dr = _cheb_lobatto_1d(28, rp + 0.5, rp + 1.1)
    N = len(r)
    u = r - rp; w = u * (2.0 * rp + u); r2, rp2 = r * r, rp * rp
    c1 = (rp2 * rp2 * (1.0 + 2.0 * g * g * rp2) - q * q) / rp2
    c2 = 1.0 + 3.0 * g * g * rp2
    P = c1 + c2 * w + (g * g) * w * w
    dP = c2 + 2.0 * (g * g) * w
    f = (w / (r2 * r2)) * P
    fp = (2.0 / (r ** 3)) * (P + w * dP) - (4.0 * w / (r ** 5)) * P
    two_m = rp2 * (1.0 + g * g * rp2) + q * q / rp2
    fpp = 2.0 * g * g - 6.0 * two_m / (r ** 4) + 20.0 * q * q / (r ** 6)
    sf = np.sqrt(f); al = fp / (2.0 * sf); be = sf / r
    kt = 1.0j * 2.0 * math.pi * TH
    e0 = np.diag(kt / sf); e1 = np.diag(sf) @ Dr
    F01 = -1.0j * 2.0 * math.sqrt(3.0) * q / (r ** 3); F2 = 2.0 * (F01 ** 2)
    R0101 = -0.5 * fpp; R0202 = -fp / (2.0 * r); R2323 = (1.0 - f) / r2
    Ric0 = R0101 + 3.0 * R0202; Ric4 = 2.0 * R0202 + 2.0 * R2323
    ein_err = max(
        float(np.max(np.abs(Ric0 + 4.0 * g * g - 0.5 * (F01 * F01 - (1.0 / 6.0) * F2)))),
        float(np.max(np.abs(Ric4 + 4.0 * g * g - 0.5 * (-(1.0 / 6.0) * F2)))),
    )
    pot = 8.0 * g * g + (1.0 / 6.0) * F2 + Ric0 + Ric4 + 2.0 * R0202
    Box_s = e0 @ e0 + e1 @ e1 + np.diag(al + 3.0 * be) @ e1
    Z = np.zeros((N, N), dtype=np.complex128)
    O20 = np.zeros((3 * N, 3 * N), dtype=np.complex128)
    O20[0:N, 0:N] = -Box_s + np.diag(al * al + 2.0 / r2 + be * be + pot)
    O20[0:N, N:2 * N] = -2.0 * np.diag(al) @ e0
    O20[N:2 * N, 0:N] = +2.0 * np.diag(al) @ e0
    O20[N:2 * N, N:2 * N] = -Box_s + np.diag(al * al + 2.0 / r2 + 6.0 * be * be + pot)
    O20[0:N, 2 * N:3 * N] = np.diag(F01) @ (e1 + np.diag(be))
    O20[N:2 * N, 2 * N:3 * N] = -np.diag(F01) @ e0
    O20[2 * N:3 * N, 0:N] = -np.diag(F01) @ (e1 + np.diag(al - be))
    O20[2 * N:3 * N, N:2 * N] = +np.diag(F01) @ e0
    O20[2 * N:3 * N, 2 * N:3 * N] = -Box_s + np.diag(2.0 / r2 + be * be + Ric4 + 8.0 * k_cs * chi * q / (r2 * r2))
    G_lift = np.vstack([e0, e1 - np.diag(be), Z])
    B_cov = np.hstack([e0, e1 + np.diag(al + 4.0 * be), Z])
    O_phys = O20 + G_lift @ B_cov
    O_cov = O_phys - xi_g * (G_lift @ B_cov)
    K_cov = -B_cov @ G_lift
    xi_t = np.sin(2.1 * r) + 1.0j * np.cos(1.7 * r)
    phi_t = np.concatenate([np.sin(1.3 * r), np.cos(1.9 * r), np.sin(2.5 * r)]) + 1.0j * np.concatenate([np.cos(1.1 * r), np.sin(1.4 * r), np.cos(2.2 * r)])
    sl = slice(4, -4)
    gxi = G_lift @ xi_t; og = O_phys @ gxi
    eOG = float(np.linalg.norm(og.reshape(3, -1)[:, sl]) / np.linalg.norm(gxi.reshape(3, -1)[:, sl]))
    op_p = O_phys @ phi_t; bo = B_cov @ op_p
    eBO = float(np.linalg.norm(bo[sl]) / np.linalg.norm(op_p.reshape(3, -1)[:, sl]))
    lhs = B_cov @ (O_cov @ phi_t); rhs = xi_g * (K_cov @ (B_cov @ phi_t))
    eBK = float(np.linalg.norm((lhs - rhs)[sl]) / np.linalg.norm(lhs[sl]))
    return dict(einstein_err=ein_err, err_OG=eOG, err_BO=eBO, err_BK=eBK)


def solve_rn5d_chiral_1d(
    rp: float, q: float, TH: float, chi: int = +1, k_cs: float = 1.0,
    xi_g: float = 1.0, Ny: int = 56, sigma_r: float = 2e-4, alpha: float = 7.0,
    n_tau: int = 1, g: float = 1.0, return_vecs: bool = False,
):
    """Exact zero-shared-code 3-component (h_04, h_14, a_4) chiral 1D radial ODE solver
    in bolt-to-infinity stretched compactified coordinates with uv_pow = 2."""
    y, D1e, D2e, D1o, D2o, wy = _cheb_folded_1d(Ny)
    om2 = 1.0 - y * y; sc = sigma_r * rp; ex = np.exp(alpha * y * y)
    ff = (y * y) / om2; fp_y = 2.0 * y / (om2 * om2); fpp_y = 2.0 * (1.0 + 3.0 * y * y) / (om2 ** 3)
    gp_y = 2.0 * alpha * y * ex; gpp_y = (2.0 * alpha + 4.0 * alpha * alpha * y * y) * ex
    r = rp + sc * ff * ex
    dr_dy = sc * (fp_y * ex + ff * gp_y)
    d2r_dy2 = sc * (fpp_y * ex + 2.0 * fp_y * gp_y + ff * gpp_y)
    dy_dr = 1.0 / dr_dy; d2y_dr2 = -d2r_dy2 / (dr_dy ** 3)

    u = r - rp; w = u * (2.0 * rp + u); r2, rp2 = r * r, rp * rp
    c1 = (rp2 * rp2 * (1.0 + 2.0 * g * g * rp2) - q * q) / rp2
    c2 = 1.0 + 3.0 * g * g * rp2
    P = c1 + c2 * w + (g * g) * w * w; dP = c2 + 2.0 * (g * g) * w
    f = (w / (r2 * r2)) * P
    fp = (2.0 / (r ** 3)) * (P + w * dP) - (4.0 * w / (r ** 5)) * P
    two_m = rp2 * (1.0 + g * g * rp2) + q * q / rp2
    fpp = 2.0 * g * g - 6.0 * two_m / (r ** 4) + 20.0 * q * q / (r ** 6)
    sf = np.sqrt(f); al = fp / (2.0 * sf); be = sf / r
    kt = 1.0j * n_tau * 2.0 * math.pi * TH
    F01 = -1.0j * 2.0 * math.sqrt(3.0) * q / (r ** 3); F2 = 2.0 * (F01 ** 2)
    R0101 = -0.5 * fpp; R0202 = -fp / (2.0 * r); R2323 = (1.0 - f) / r2
    Ric0 = R0101 + 3.0 * R0202; Ric4 = 2.0 * R0202 + 2.0 * R2323
    pot = 8.0 * g * g + (1.0 / 6.0) * F2 + Ric0 + Ric4 + 2.0 * R0202

    Crr = np.zeros((Ny, 3, 3), dtype=np.complex128)
    Cr = np.zeros((Ny, 3, 3), dtype=np.complex128)
    C0 = np.zeros((Ny, 3, 3), dtype=np.complex128)
    for c in range(3):
        Crr[:, c, c] = -f
        Cr[:, c, c] = -(fp + 3.0 * f / r)
    C0[:, 0, 0] = -kt * kt / f + al * al + 2.0 / r2 + be * be + pot
    C0[:, 0, 1] = -2.0 * al * (kt / sf)
    C0[:, 1, 0] = +2.0 * al * (kt / sf)
    C0[:, 1, 1] = -kt * kt / f + al * al + 2.0 / r2 + 6.0 * be * be + pot
    Cr[:, 0, 2] = F01 * sf; C0[:, 0, 2] = F01 * be
    C0[:, 1, 2] = -F01 * (kt / sf)
    Cr[:, 2, 0] = -F01 * sf; C0[:, 2, 0] = -F01 * (al - be)
    C0[:, 2, 1] = +F01 * (kt / sf)
    C0[:, 2, 2] = -kt * kt / f + 2.0 / r2 + be * be + Ric4 + 8.0 * k_cs * chi * q / (r2 * r2)

    if xi_g != 1.0:
        w_gf = 1.0 - xi_g
        al_p = (fpp * sf - fp * al) / (2.0 * f)
        be_p = (al - be) / r
        C0[:, 0, 0] += w_gf * (kt * kt / f)
        Cr[:, 0, 1] += w_gf * kt; C0[:, 0, 1] += w_gf * kt * (al + 4.0 * be) / sf
        Cr[:, 1, 0] += w_gf * kt; C0[:, 1, 0] -= w_gf * kt * (al + be) / sf
        Crr[:, 1, 1] += w_gf * f
        Cr[:, 1, 1] += w_gf * (fp + 3.0 * be * sf)
        C0[:, 1, 1] += w_gf * (sf * (al_p + 4.0 * be_p) - be * (al + 4.0 * be))

    s2 = 1.0 / math.sqrt(2.0)
    U3i = np.array([[+1.0j * s2, -1.0j * s2, 0.0], [s2, s2, 0.0], [0.0, 0.0, 1.0]], dtype=np.complex128)
    U3 = np.linalg.inv(U3i)
    Hrr = np.einsum("ab,nbc,cd->nad", U3, Crr, U3i)
    Hr = np.einsum("ab,nbc,cd->nad", U3, Cr, U3i)
    H0 = np.einsum("ab,nbc,cd->nad", U3, C0, U3i)

    inf = om2 ** 2; dinf = -4.0 * y * om2; d2inf = -4.0 * om2 + 8.0 * y * y
    M0l, Mrl, Mrrl = [], [], []
    for b_h in (-1, +1, 0):
        m_b = abs(n_tau + b_h); odd = (m_b % 2 == 1)
        D1y, D2y = (D1o, D2o) if odd else (D1e, D2e)
        kx = m_b - 1 if odd else m_b
        yk = np.ones(Ny) if kx == 0 else y ** kx
        dyk = np.zeros(Ny) if kx == 0 else kx * (y ** (kx - 1))
        d2yk = np.zeros(Ny) if kx <= 1 else kx * (kx - 1) * (y ** (kx - 2))
        fb = yk * inf; dfb = dyk * inf + yk * dinf; d2fb = d2yk * inf + 2.0 * dyk * dinf + yk * d2inf
        fy1 = fb[:, None] * D1y + np.diag(dfb)
        fy2 = fb[:, None] * D2y + 2.0 * dfb[:, None] * D1y + np.diag(d2fb)
        M0l.append(fb); Mrl.append(dy_dr[:, None] * fy1)
        Mrrl.append((dy_dr ** 2)[:, None] * fy2 + d2y_dr2[:, None] * fy1)

    A = np.zeros((3 * Ny, 3 * Ny), dtype=np.complex128)
    M = np.zeros((3 * Ny, 3 * Ny), dtype=np.complex128)
    for b in range(3):
        M[b * Ny:(b + 1) * Ny, b * Ny:(b + 1) * Ny] = np.diag(M0l[b])
        for a in range(3):
            A[a * Ny:(a + 1) * Ny, b * Ny:(b + 1) * Ny] = (
                Hrr[:, a, b][:, None] * Mrrl[b]
                + Hr[:, a, b][:, None] * Mrl[b]
                + np.diag(H0[:, a, b] * M0l[b])
            )
    Br = np.zeros((Ny, 1, 3), dtype=np.complex128); B0 = np.zeros((Ny, 1, 3), dtype=np.complex128)
    B0[:, 0, 0] = kt / sf; Br[:, 0, 1] = sf; B0[:, 0, 1] = al + 4.0 * be
    HBr = np.einsum("nab,bc->nac", Br, U3i); HB0 = np.einsum("nab,bc->nac", B0, U3i)
    Bm = np.zeros((Ny, 3 * Ny), dtype=np.complex128)
    for b in range(3):
        Bm[:, b * Ny:(b + 1) * Ny] = HBr[:, 0, b][:, None] * Mrl[b] + np.diag(HB0[:, 0, b] * M0l[b])

    # Covariant L^2(r^3 dr) weights (mult 2 for h_04, h_14 vs 1 for a_4!)
    w1d = wy * dr_dy * (r ** 3)
    vals, vecs = la.eig(A, M)
    ok = np.isfinite(vals)
    vals, vecs = vals[ok], vecs[:, ok]
    order = np.argsort(np.abs(vals))
    modes = []
    for idx in order[:14]:
        v = vecs[:, idx]; fv = M @ v
        bres = float(np.linalg.norm(Bm @ v) / max(np.linalg.norm(fv), 1e-30))
        if bres > 0.05:
            continue
        f_hel = fv.reshape(3, Ny)
        f_raw = U3i @ f_hel
        # Exact DeWitt L^2(r^3 dr) weights: G_DW = (1/2) m_p = 1 for off-diag h_04, h_14 and 1 for a_4!
        # Matches exact Krein-Hermiticity eta_J = diag(+1, +1, -1) of O_cov^(3).
        H2 = float(np.sum(w1d * (np.abs(f_raw[0]) ** 2 + np.abs(f_raw[1]) ** 2)))
        A2 = float(np.sum(w1d * (np.abs(f_raw[2]) ** 2)))
        entry = dict(
            lam=complex(vals[idx]), lam_re=float(vals[idx].real), lam_im=float(vals[idx].imag),
            B_res=bres, a_frac=A2 / max(H2 + A2, 1e-30),
        )
        if return_vecs:
            entry["v"] = v; entry["A"] = A; entry["M"] = M; entry["w1d"] = w1d; entry["U3i"] = U3i
        modes.append(entry)
    return modes


def petermann_and_overlap_1d(A, M, w1d, U3i, lam1: complex, v1: np.ndarray, v2: np.ndarray | None = None):
    """Exact continuum Clenshaw-Curtis + sqrt(g) DeWitt-weighted Petermann factor K_P^cov in 1D.
    With exact DeWitt metric D3 = diag(1, 1, 1) on (h_04, h_14, a_4) (since (1/2)*m_p = 1 for
    off-diagonal metric pairs h_04, h_14 and 1 for a_4), O_cov^(3) is Krein-Hermitian under
    eta_J = diag(+1, +1, -1), enforcing exact broken-PT equipartition a_frac^DW = 1/2 and
    real-branch Krein identity K_P^cov = (1 - 2 * a_frac^DW)^(-2)."""
    Ny = len(w1d)
    D3 = np.diag([1.0, 1.0, 1.0])
    W_hel = U3i.conj().T @ D3 @ U3i
    Wi_hel = np.linalg.inv(W_hel)
    vals_l, vecs_l = la.eig(A.conj().T, M.conj().T)
    ok = np.isfinite(vals_l)
    vals_l, vecs_l = vals_l[ok], vecs_l[:, ok]
    u_l = vecs_l[:, int(np.argmin(np.abs(vals_l - lam1.conjugate())))]
    f1 = (M @ v1).reshape(3, Ny)
    u3 = u_l.reshape(3, Ny)
    nf1_sq = float(np.real(np.einsum("ai,ab,bi,i->", f1.conj(), W_hel, f1, w1d)))
    nu_sq = float(np.real(np.einsum("ai,ab,bi,i->", u3.conj(), Wi_hel, u3, 1.0 / w1d)))
    ip = complex(np.vdot(u_l, M @ v1))
    kp_cov = float((nu_sq * nf1_sq) / max(abs(ip) ** 2, 1e-30))
    ov = None
    if v2 is not None:
        f2 = (M @ v2).reshape(3, Ny)
        nf2_sq = float(np.real(np.einsum("ai,ab,bi,i->", f2.conj(), W_hel, f2, w1d)))
        ip12 = complex(np.einsum("ai,ab,bi,i->", f1.conj(), W_hel, f2, w1d))
        ov = float(abs(ip12) / math.sqrt(max(nf1_sq * nf2_sq, 1e-30)))
    return kp_cov, ov


# ===========================================================================
# 2. GATE P9-01 MASTER RUNNER
# ===========================================================================
def run_gate_p9_01(fast: bool = False, write: bool = True):
    t0 = time.time()
    print("=" * 78)
    print("GATE P9-01: 5D Chiral Chern-Simons SU(2)_L x SU(2)_R Splitting,")
    print("            Zero-Shared-Code 1D ODE, Spherically Symmetric PT-EP & CCLP Lifting")
    print("=" * 78)

    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    import p9_00_5d_general_m_dewitt_core as p9

    # -----------------------------------------------------------------------
    # SUB-GATE P9-01A: Zero-Shared-Code 1D Oracles & 1D-vs-2D Parity
    # -----------------------------------------------------------------------
    th08 = rn5d_static_thermo(0.80, 1e-3)
    oracles_1d = {}
    for chi, lbl in [(+1, "SU2_R_chi+1"), (-1, "SU2_L_chi-1")]:
        oc = rn5d_chiral_1d_patch_oracles(th08["rp"], th08["q_star"], th08["TH"], chi=chi, xi_g=0.4)
        print(f"  [P9-01A] 1D Oracle {lbl}: Ein={oc['einstein_err']:.2e} OG={oc['err_OG']:.2e} BO={oc['err_BO']:.2e} BK={oc['err_BK']:.2e}")
        assert oc["einstein_err"] < 1e-13 and oc["err_OG"] < 1e-10 and oc["err_BO"] < 5e-10 and oc["err_BK"] < 5e-10
        oracles_1d[lbl] = oc

    # 9-10 digit 1D vs 2D parity at r_*=0.80, T_H=1e-3 (AND exact 3+3 multiplet degeneracy!)
    Ny_par = 52
    m1_R = solve_rn5d_chiral_1d(th08["rp"], th08["q_star"], th08["TH"], chi=+1, Ny=Ny_par, sigma_r=2e-4, alpha=6.5)[0]
    m1_L = solve_rn5d_chiral_1d(th08["rp"], th08["q_star"], th08["TH"], chi=-1, Ny=Ny_par, sigma_r=2e-4, alpha=6.5)
    m1_Lp = [m for m in m1_L if m["lam_im"] > 0.1][0]

    bh08 = p9.CCLP5DGeometry.from_rp_a_b_q(th08["rp"], 0.0, 0.0, th08["q_star"])
    sec2d = {}
    for mp, ms, tag in [(0, 0, "0,0"), (1, 1, "+1,+1"), (-1, -1, "-1,-1"), (1, -1, "+1,-1"), (-1, 1, "-1,+1")]:
        ms2 = [m for m in p9.solve_5d_general_m_modes(bh08, 1, mp, ms, Ny=Ny_par, Nx=4, sigma_r=2e-4, alpha=6.5, k_eigs=8) if m["B_res"] < 0.05]
        sec2d[tag] = ms2
    # Extract SU(2)_R triplet (0,0)_R, (+1,+1), (-1,-1) and SU(2)_L triplet (0,0)_L, (+1,-1), (-1,+1)
    r2_00 = min(sec2d["0,0"], key=lambda z: abs(z["lam"] - m1_R["lam"]))["lam"]
    r2_pp = min(sec2d["+1,+1"], key=lambda z: abs(z["lam"] - m1_R["lam"]))["lam"]
    r2_mm = min(sec2d["-1,-1"], key=lambda z: abs(z["lam"] - m1_R["lam"]))["lam"]
    l2_00 = min(sec2d["0,0"], key=lambda z: abs(z["lam"] - m1_Lp["lam"]))["lam"]
    l2_pm = min(sec2d["+1,-1"], key=lambda z: abs(z["lam"] - m1_Lp["lam"]))["lam"]
    l2_mp = min(sec2d["-1,+1"], key=lambda z: abs(z["lam"] - m1_Lp["lam"]))["lam"]

    diff_1d2d_R = float(abs(m1_R["lam"] - r2_pp) / abs(m1_R["lam"]))
    diff_1d2d_L = float(abs(m1_Lp["lam"] - l2_pm) / abs(m1_Lp["lam"]))
    trip_R_spread = float(max(abs(r2_00 - r2_pp), abs(r2_mm - r2_pp)) / abs(r2_pp))
    trip_L_spread = float(max(abs(l2_00 - l2_pm), abs(l2_mp - l2_pm)) / abs(l2_pm))
    print(f"  [P9-01A] 1D vs 2D SU(2)_R: 1D={m1_R['lam_re']:.12f} | 2D={r2_pp.real:.12f} | rel_diff={diff_1d2d_R:.2e} | triplet_spread={trip_R_spread:.2e}")
    print(f"  [P9-01A] 1D vs 2D SU(2)_L: 1D={m1_Lp['lam_re']:.10f}+{m1_Lp['lam_im']:.10f}i | 2D={l2_pm.real:.10f}+{l2_pm.imag:.10f}i | rel_diff={diff_1d2d_L:.2e} | triplet_spread={trip_L_spread:.2e}")
    assert diff_1d2d_R < 1e-9 and diff_1d2d_L < 1e-8
    assert trip_R_spread < 1e-9 and trip_L_spread < 1e-9
    parity_1d2d = dict(
        Ny=Ny_par,
        su2_R=dict(lam_1d=m1_R["lam_re"], lam_2d_pp=float(r2_pp.real), lam_2d_00=float(r2_00.real), lam_2d_mm=float(r2_mm.real), rel_diff_1d2d=diff_1d2d_R, triplet_spread=trip_R_spread),
        su2_L=dict(lam_1d_re=m1_Lp["lam_re"], lam_1d_im=m1_Lp["lam_im"], lam_2d_pm_re=float(l2_pm.real), lam_2d_pm_im=float(l2_pm.imag), rel_diff_1d2d=diff_1d2d_L, triplet_spread=trip_L_spread),
    )

    # -----------------------------------------------------------------------
    # SUB-GATE P9-01B: Theorem 1 Multi-Radius Slope Law & Continuous k_CS Sweep
    # -----------------------------------------------------------------------
    radius_rows = []
    for rs in [0.60, 0.80, 1.00]:
        # Choose T_H well below T_EP^CS for each r_* so both SU(2)_R and SU(2)_L are cleanly real!
        T_low = 3e-6 if rs == 0.60 else 1e-5
        th_r = rn5d_static_thermo(rs, T_low)
        mR = solve_rn5d_chiral_1d(th_r["rp"], th_r["q_star"], th_r["TH"], chi=+1, Ny=64, sigma_r=0.2 * T_low, alpha=11.0)[0]
        mL = solve_rn5d_chiral_1d(th_r["rp"], th_r["q_star"], th_r["TH"], chi=-1, Ny=64, sigma_r=0.2 * T_low, alpha=11.0)[0]
        sR_num = mR["lam_re"] / th_r["TH"]
        sL_num = mL["lam_re"] / th_r["TH"]
        err_R = abs(sR_num - th_r["slope_R"]) / th_r["slope_R"]
        err_L = abs(sL_num - th_r["slope_L"]) / th_r["slope_L"]
        print(f"  [P9-01B] r*={rs:.2f} (T={T_low:.0e}, I_L/I_R={th_r['I_ratio']:6.3f}x): R={sR_num:.4f} (pred {th_r['slope_R']:.4f}, {err_R*100:.3f}%) | L={sL_num:.4f} (pred {th_r['slope_L']:.4f}, {err_L*100:.3f}%)")
        assert err_R < 0.005 and err_L < 0.03 and abs(mL["lam_im"]) < 1e-8
        radius_rows.append(dict(
            r_star=rs, T_H=T_low, I_R=th_r["I_R"], I_L=th_r["I_L"], I_ratio=th_r["I_ratio"],
            pred_R=th_r["slope_R"], num_R=sR_num, rel_err_R=err_R,
            pred_L=th_r["slope_L"], num_L=sL_num, rel_err_L=err_L,
        ))

    # Continuous Chern-Simons coupling dial k_CS / k_SUGRA in [0, 1] at r_*=0.80, T_H=1e-3 (1D exact!)
    kcs_rows = []
    for kcs in [0.0, 0.2, 0.4, 0.6, 0.8, 0.90, 0.94, 0.96, 1.0]:
        mR = solve_rn5d_chiral_1d(th08["rp"], th08["q_star"], th08["TH"], chi=+1, k_cs=kcs, Ny=54, sigma_r=2e-4, alpha=6.5)[0]
        mL_all = solve_rn5d_chiral_1d(th08["rp"], th08["q_star"], th08["TH"], chi=-1, k_cs=kcs, Ny=54, sigma_r=2e-4, alpha=6.5)
        mL = mL_all[0]
        kcs_rows.append(dict(
            k_cs=kcs,
            lam_R_over_T=mR["lam_re"] / th08["TH"], a_R=mR["a_frac"],
            lam_L_re_over_T=mL["lam_re"] / th08["TH"], lam_L_im_over_T=abs(mL["lam_im"]) / th08["TH"], a_L=mL["a_frac"],
        ))
    print(f"  [P9-01B] k_CS=0 SO(4) degeneracy: R={kcs_rows[0]['lam_R_over_T']:.6f} vs L={kcs_rows[0]['lam_L_re_over_T']:.6f} (diff={abs(kcs_rows[0]['lam_R_over_T']-kcs_rows[0]['lam_L_re_over_T']):.2e})")
    assert abs(kcs_rows[0]["lam_R_over_T"] - kcs_rows[0]["lam_L_re_over_T"]) < 1e-10
    assert kcs_rows[-1]["lam_L_im_over_T"] > 400.0

    # -----------------------------------------------------------------------
    # SUB-GATE P9-01C: Spherically Symmetric Chiral CS PT-EP (r*=0.80, a=b=0)
    # -----------------------------------------------------------------------
    def _eval_L_pair_1d(T_val, Ny=58, sr_fac=0.20, alpha=7.5, return_vecs=False):
        th = rn5d_static_thermo(0.80, T_val)
        ms = solve_rn5d_chiral_1d(th["rp"], th["q_star"], th["TH"], chi=-1, Ny=Ny, sigma_r=sr_fac * T_val, alpha=alpha, return_vecs=return_vecs)
        # Filter to the two colliding j_L=1 modes near Re(lam) in [0.05, 0.85]
        cands = [m for m in ms if 0.05 < m["lam_re"] < 0.85]
        cands.sort(key=lambda z: (abs(z["lam_im"]) < 1e-5, abs(z["lam"] - 0.32)))
        cpx = [m for m in cands if abs(m["lam_im"]) > 1e-5]
        if len(cpx) >= 2:
            cpx.sort(key=lambda z: -z["lam_im"])
            return cpx[0], cpx[1], True
        reals = sorted([m for m in cands if abs(m["lam_im"]) <= 1e-5], key=lambda z: z["lam_re"])
        return reals[0], reals[1], False

    def _bisect_T_ep(Ny, sr_fac, alpha):
        T_lo, T_hi = 3.00e-4, 3.25e-4
        _, _, is_c_lo = _eval_L_pair_1d(T_lo, Ny=Ny, sr_fac=sr_fac, alpha=alpha)
        _, _, is_c_hi = _eval_L_pair_1d(T_hi, Ny=Ny, sr_fac=sr_fac, alpha=alpha)
        assert (not is_c_lo) and is_c_hi, f"PT-EP bracket failed: lo={is_c_lo}, hi={is_c_hi}"
        tl, th_b = T_lo, T_hi
        for _ in range(18):
            tm = 0.5 * (tl + th_b)
            _, _, ic = _eval_L_pair_1d(tm, Ny=Ny, sr_fac=sr_fac, alpha=alpha)
            if ic:
                th_b = tm
            else:
                tl = tm
        return 0.5 * (tl + th_b)

    # Mandatory bracket, bisection & 2-grid convergence check (Ny=58 -> Ny=72) of T_EP^CS!
    T_ep_Ny58 = _bisect_T_ep(58, 0.20, 7.5)
    T_ep_Ny72 = _bisect_T_ep(72, 0.15, 8.0)
    T_ep_grid_shift = abs(T_ep_Ny72 - T_ep_Ny58) / T_ep_Ny72
    T_ep_1d = T_ep_Ny72
    assert T_ep_grid_shift < 2e-4, f"T_EP grid drift too large: {T_ep_grid_shift}"

    # Two-sided square-root fit Delta_lam^2 = c * (T - T_EP) on converged Ny=72 grid:
    # Real side: -(lam_2 - lam_1)^2 / 4 < 0; Complex side: +(Im lam)^2 > 0!
    T_scan = [2.6e-4, 2.8e-4, 2.95e-4, 3.05e-4, 3.10e-4, 3.13e-4, 3.16e-4, 3.20e-4, 3.30e-4, 3.50e-4, 4.00e-4, 6.00e-4, 1.00e-3]
    ptep_scan = []
    fit_T, fit_y = [], []
    # TRUE Hermitian calibration at q=0 (vacuum Schwarzschild-AdS5, F_01 = 0, strictly self-adjoint):
    rp_vac = 0.80
    TH_vac = (1.0 + 2.0 * rp_vac * rp_vac) / (2.0 * math.pi * rp_vac)
    m_vac = solve_rn5d_chiral_1d(rp_vac, 0.0, TH_vac, chi=+1, k_cs=0.0, Ny=54, sigma_r=0.10, alpha=2.5, return_vecs=True)[0]
    kp_herm_q0_cal, _ = petermann_and_overlap_1d(m_vac["A"], m_vac["M"], m_vac["w1d"], m_vac["U3i"], m_vac["lam"], m_vac["v"])
    # Charged k_CS=0 Krein baseline (non-Hermitian via purely imaginary F_01, obeying (1 - 2 a_frac)^(-2)):
    m_cal = solve_rn5d_chiral_1d(th08["rp"], th08["q_star"], th08["TH"], chi=+1, k_cs=0.0, Ny=54, sigma_r=2e-4, alpha=6.5, return_vecs=True)[0]
    kp_kcs0_krein, _ = petermann_and_overlap_1d(m_cal["A"], m_cal["M"], m_cal["w1d"], m_cal["U3i"], m_cal["lam"], m_cal["v"])
    kp_kcs0_pred = 1.0 / ((1.0 - 2.0 * m_cal["a_frac"]) ** 2)
    for Tv in T_scan:
        m1, m2, ic = _eval_L_pair_1d(Tv, Ny=72, sr_fac=0.15, alpha=8.0, return_vecs=True)
        kp1, ov12 = petermann_and_overlap_1d(m1["A"], m1["M"], m1["w1d"], m1["U3i"], m1["lam"], m1["v"], m2["v"])
        dsq = (m1["lam_im"] ** 2) if ic else (-0.25 * (m2["lam_re"] - m1["lam_re"]) ** 2)
        if abs(Tv - T_ep_1d) < 3.5e-5:
            fit_T.append(Tv); fit_y.append(dsq)
        krein_pred = (1.0 / ((1.0 - 2.0 * m1["a_frac"]) ** 2)) if (not ic) else None
        ptep_scan.append(dict(
            T_H=Tv, broken_pt=ic,
            lam1_re=m1["lam_re"], lam1_im=m1["lam_im"], a1=m1["a_frac"],
            lam2_re=m2["lam_re"], lam2_im=m2["lam_im"], a2=m2["a_frac"],
            delta_sq=dsq, K_P_cov=kp1, krein_kp_pred=krein_pred, overlap_cov=ov12,
        ))
    # Verify exact Krein equipartition a_frac^DW = 1/2 in broken-PT phase & real-branch Krein law:
    cpx_a1 = [r["a1"] for r in ptep_scan if r["broken_pt"]]
    max_equip_err = max(abs(a - 0.5) for a in cpx_a1)
    assert max_equip_err < 5e-4, f"Broken-PT Krein equipartition violated: {max_equip_err}"
    real_krein_errs = [abs(r["K_P_cov"] - r["krein_kp_pred"]) / r["krein_kp_pred"] for r in ptep_scan if not r["broken_pt"]]
    assert max(real_krein_errs) < 0.02, f"Real-branch Krein K_P law violated: {real_krein_errs}"
    # Linear fit of delta_sq vs T_H around T_EP:
    c_lin, b_lin = np.polyfit(fit_T, fit_y, 1)
    y_pred = c_lin * np.array(fit_T) + b_lin
    R2_ep = float(1.0 - np.sum((np.array(fit_y) - y_pred) ** 2) / np.sum((np.array(fit_y) - np.mean(fit_y)) ** 2))
    T_ep_fit = float(-b_lin / c_lin)
    max_kp = max(r["K_P_cov"] for r in ptep_scan)
    max_ov = max(r["overlap_cov"] for r in ptep_scan)
    print(f"  [P9-01C] Spherically symmetric chiral CS PT-EP: T_EP(Ny=72)={T_ep_Ny72:.7e} vs Ny=58 {T_ep_Ny58:.7e} (shift={T_ep_grid_shift:.2e}, fit={T_ep_fit:.7e}, R^2={R2_ep:.6f})")
    print(f"           True Hermitian cal (q=0) K_P^cov={kp_herm_q0_cal:.5f} | charged k_CS=0 Krein K_P^cov={kp_kcs0_krein:.4f} (pred {kp_kcs0_pred:.4f})")
    print(f"           Peak K_P^cov={max_kp:.1f} | peak overlap={max_ov:.5f} | broken-PT Krein equipartition max|a_frac-0.5|={max_equip_err:.2e}")
    assert R2_ep > 0.999 and max_kp > 500.0 and max_ov > 0.99 and 0.99 < kp_herm_q0_cal < 1.02

    # 2D PDE verification of PT-EP bracket, 5-corner R_xi invariance, grid convergence, and K_cov ghost gap!
    th_lo2 = rn5d_static_thermo(0.80, 3.00e-4)
    th_hi2 = rn5d_static_thermo(0.80, 3.25e-4)
    m2_lo = [m for m in p9.solve_5d_general_m_modes(p9.CCLP5DGeometry.from_rp_a_b_q(th_lo2["rp"], 0.0, 0.0, th_lo2["q_star"]), 1, 1, -1, Ny=44, Nx=4, sigma_r=6e-5, alpha=7.5, sigma_shift=0.32, k_eigs=6) if m["B_res"] < 0.05]
    m2_hi = [m for m in p9.solve_5d_general_m_modes(p9.CCLP5DGeometry.from_rp_a_b_q(th_hi2["rp"], 0.0, 0.0, th_hi2["q_star"]), 1, 1, -1, Ny=44, Nx=4, sigma_r=6.5e-5, alpha=7.5, sigma_shift=0.32, k_eigs=6) if m["B_res"] < 0.05]
    assert all(abs(m["lam_im"]) < 1e-4 for m in m2_lo[:2]) and any(abs(m["lam_im"]) > 0.03 for m in m2_hi[:2])
    print(f"  [P9-01C] 2D PDE bracket verified: T=3.00e-4 real ({m2_lo[0]['lam_re']:.5f}, {m2_lo[1]['lam_re']:.5f}) -> T=3.25e-4 cpx ({m2_hi[0]['lam_re']:.5f} +- {abs(m2_hi[0]['lam_im']):.5f}i)")

    # 5-corner R_xi invariance at T_H = 1e-3 on 2D PDE L+ (+1, -1)!
    corners = [(1.0, 1.0), (0.4, 2.5), (2.5, 0.4)] if fast else [(1.0, 1.0), (0.4, 0.4), (0.4, 2.5), (2.5, 0.4), (2.5, 2.5)]
    rxi_rows = []
    for xg, xA in corners:
        ms_c = [m for m in p9.solve_5d_general_m_modes(bh08, 1, 1, -1, Ny=44, Nx=4, sigma_r=2e-4, alpha=7.0, xi_g=xg, xi_A=xA, sigma_shift=0.386 + 0.422j, k_eigs=4) if m["B_res"] < 0.05]
        mh = min(ms_c, key=lambda z: abs(z["lam"] - (0.38656 + 0.42196j)))
        rxi_rows.append(dict(xi_g=xg, xi_A=xA, lam_re=mh["lam_re"], lam_im=mh["lam_im"], B_res=mh["B_res"], a_frac=mh["a_frac"]))
    ref_c = complex(rxi_rows[0]["lam_re"], rxi_rows[0]["lam_im"])
    rxi_spread = float(max(abs(complex(r["lam_re"], r["lam_im"]) - ref_c) for r in rxi_rows) / abs(ref_c))
    # Ghost K_cov gap check at T_H=1e-3 in (+1, -1):
    Ak, Mk = p9.assemble_5d_ghost_kcov_general_m(bh08, 1, 1, -1, Ny=36, Nx=4, sigma_r=2e-4, alpha=7.0)
    vk_gh, _ = spla.eigs(Ak, k=6, M=Mk, sigma=0.386 + 0.422j, which="LM", tol=1e-9)
    ghost_dist = float(np.min(np.abs(vk_gh - ref_c)))
    print(f"  [P9-01C] 2D 5-corner R_xi spread={rxi_spread:.2e} | exact K_cov ghost dist={ghost_dist:.4f}")
    assert rxi_spread < 2e-4 and ghost_dist > 0.30

    # -----------------------------------------------------------------------
    # SUB-GATE P9-01D: Rotating 1/16-BPS CCLP Equal-Spin vs Unequal-Spin Lifting
    # -----------------------------------------------------------------------
    cclp_lifting = {}
    for key, (a, b) in [("equal_025_025", (0.25, 0.25)), ("unequal_020_035", (0.20, 0.35))]:
        rp_c, q_c, thm_c = p9.rp_for_near_bps_TH(a, b, 1e-3)
        bh_c = p9.CCLP5DGeometry.from_rp_a_b_q(rp_c, a, b, q_c)
        Ny_c, Nx_c = (38, 8) if fast else (42, 8)
        sec_out = {}
        # Find m2,3 in (0,0), (+1,-1), (-1,+1) and lifted mode in (+1,+1), (-1,-1)
        for mp, ms, tag, sh in [
            (0, 0, "0,0_m23", 0.32 + 0.61j),
            (1, -1, "+1,-1_lo", 0.31 + 0.62j if a == b else 0.18 + 0.35j),
            (1, -1, "+1,-1_hi", 0.31 - 0.62j if a == b else 0.52 - 1.09j),
            (-1, 1, "-1,+1_lo", 0.31 - 0.62j if a == b else 0.18 - 0.35j),
            (1, 1, "+1,+1", -0.50 - 0.89j if a == b else -0.38 - 0.63j),
            (-1, -1, "-1,-1", -0.50 + 0.89j if a == b else -0.38 + 0.63j),
        ]:
            ms_c = [m for m in p9.solve_5d_general_m_modes(bh_c, 1, mp, ms, Ny=Ny_c, Nx=Nx_c, sigma_r=2e-4, alpha=7.0, sigma_shift=sh, k_eigs=6) if m["B_res"] < 0.05]
            mh = min(ms_c, key=lambda z: abs(z["lam"] - sh))
            sec_out[tag] = dict(lam_re=mh["lam_re"], lam_im=mh["lam_im"], B_res=mh["B_res"], a_frac=mh["a_frac"])
        cclp_lifting[key] = dict(a=a, b=b, rp=rp_c, q_star=q_c, sectors=sec_out)
        if a == b:
            eq_diff = abs(complex(sec_out["0,0_m23"]["lam_re"], sec_out["0,0_m23"]["lam_im"]) - complex(sec_out["+1,-1_lo"]["lam_re"], sec_out["+1,-1_lo"]["lam_im"])) / abs(complex(sec_out["0,0_m23"]["lam_re"], sec_out["0,0_m23"]["lam_im"]))
            print(f"  [P9-01D] Equal-spin (0.25,0.25) SU(2)_L m2,3: (0,0)={sec_out['0,0_m23']['lam_re']:+.6f}{sec_out['0,0_m23']['lam_im']:+.6f}i | (+1,-1)={sec_out['+1,-1_lo']['lam_re']:+.6f}{sec_out['+1,-1_lo']['lam_im']:+.6f}i | rel_diff={eq_diff:.2e}")
            assert eq_diff < 5e-4
            cclp_lifting[key]["su2_L_rel_diff"] = float(eq_diff)
        else:
            split_mag = abs(complex(sec_out["+1,-1_lo"]["lam_re"], sec_out["+1,-1_lo"]["lam_im"]) - complex(sec_out["0,0_m23"]["lam_re"], sec_out["0,0_m23"]["lam_im"]))
            print(f"  [P9-01D] Unequal-spin (0.20,0.35) SU(2)_L->U(1)_L lifting: (0,0)={sec_out['0,0_m23']['lam_re']:+.5f}{sec_out['0,0_m23']['lam_im']:+.5f}i -> (+1,-1)_lo={sec_out['+1,-1_lo']['lam_re']:+.5f}{sec_out['+1,-1_lo']['lam_im']:+.5f}i, hi={sec_out['+1,-1_hi']['lam_re']:+.5f}{sec_out['+1,-1_hi']['lam_im']:+.5f}i (|dlam|={split_mag:.4f})")
            assert split_mag > 0.20
            cclp_lifting[key]["lifting_mag"] = float(split_mag)

    elapsed = time.time() - t0
    out = dict(
        gate="P9-01", status="PASS", elapsed_sec=round(elapsed, 2),
        oracles_1d=oracles_1d,
        parity_1d_vs_2d=parity_1d2d,
        theorem1_multi_radius=radius_rows,
        k_cs_sweep=kcs_rows,
        chiral_cs_ptep=dict(
            r_star=0.80,
            T_EP_bisect=T_ep_Ny72,
            T_EP_bisect_Ny58=T_ep_Ny58,
            T_EP_bisect_Ny72=T_ep_Ny72,
            T_EP_grid_rel_shift=T_ep_grid_shift,
            T_EP_fit=T_ep_fit,
            R2_sqrt_fit=R2_ep,
            K_P_cov_hermitian_q0_cal=kp_herm_q0_cal,
            K_P_cov_kcs0_krein=kp_kcs0_krein,
            K_P_cov_kcs0_krein_pred=kp_kcs0_pred,
            broken_pt_krein_equipartition_max_err=max_equip_err,
            real_branch_krein_max_rel_err=float(max(real_krein_errs)),
            peak_K_P_cov=max_kp,
            peak_overlap_cov=max_ov,
            bracket_2d=dict(T_lo=3.00e-4, lam_lo=[m2_lo[0]["lam_re"], m2_lo[1]["lam_re"]], T_hi=3.25e-4, lam_hi_re=m2_hi[0]["lam_re"], lam_hi_im=abs(m2_hi[0]["lam_im"])),
            rxi_5corner_T1e3=dict(rel_spread=rxi_spread, corners=rxi_rows),
            ghost_Kcov_dist_T1e3=ghost_dist,
            scan_1d=ptep_scan,
        ),
        cclp_rotational_lifting=cclp_lifting,
    )
    if write:
        p_out = DATA_DIR / "gate_p9_01_cs_chiral_splitting_and_ptep.json"
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_text(json.dumps(out, indent=2) + "\n")
        print(f"  Wrote {p_out}")
    print(f"GATE P9-01 PASSED in {elapsed:.1f}s")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    run_gate_p9_01(fast=args.fast, write=not args.no_write)
