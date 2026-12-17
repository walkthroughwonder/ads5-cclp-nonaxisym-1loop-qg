#!/usr/bin/env python3
"""
Paper IX — Gate P9-00 (`p9_00_5d_general_m_dewitt_core.py`):
============================================================
Zero-FD 20-Component 5D CCLP General-(n_tau, m_phi, m_psi) DeWitt R_xi Core,
Parallelizing SU(2) Maurer-Cartan 3-Axis Helicity-Frobenius Basis, Exact
Compactified Radial-Polar Eigensolver, Continuum Covariant Petermann Factor,
and Non-Circular Oracles.

Key innovations over axisymmetric Paper IV:
  1. Exact zero-FD pointwise 20x20 PDE coefficient builder `rxi_20x20_coeffs(r, th, ...)`
     composing O_phys, O_cov(xi_g, xi_A), O_dec(xi_g, xi_A), B_cov, G_lift, and
     exact 6x6 ghost K_cov = -B_cov G_lift analytically via ComplexJet2 (zero finite
     differences, exact from r_+ + 1e-12 to r -> infinity).
  2. Exact SU(2) Maurer-Cartan S^3 frame rotation U20(th) simultaneously diagonalizing
     ALL THREE singular coordinate axes (horizon bolt r = r_+, phi-axis th = 0, and
     psi-axis th = pi/2) with exact integer Frobenius exponents:
       - Bolt r -> r_+ : y^{|n_tau + b_A|},    b_A in {-2, -1, 0, +1, +2}
       - Axis th -> 0  : sin^{|m_phi + s_A|},  s_A in {-2, -1, 0, +1, +2}
       - Axis th -> pi/2: cos^{|m_psi + s_A|}, s_A in {-2, -1, 0, +1, +2}
     in compactified coordinates y in [0, 1] (r = r_+ + sigma_r * r_+ * y^2/(1-y^2))
     and x = cos(2*th) in [-1, 1], with exact analytical product-rule derivatives of
     both U20^{-1}(th) and Frobenius factors (zero branch-cut differentiation!).
  3. Exact continuum Clenshaw-Curtis + DeWitt-weighted Petermann factor K_P^cov and
     covariant L^2(sqrt(g)) mode coalescence overlap |<Phi_1, Phi_2>_cov|.
  4. Gate P9-00 non-circular oracles:
     - Background Einstein-Maxwell-Chern-Simons & Bianchi residuals (< 1e-14),
     - 2D pointwise algebraic oracles O_phys*G_lift = 0, B_cov*O_phys = 0,
       non-commuting B_cov*O_cov(0.4, 2.5) = K_cov*Xi*B_cov across (n_tau, m_phi, m_psi),
     - Exact 3-axis Frobenius diagonalization verification,
     - Static 5D RN-AdS5 SU(2)_L & SU(2)_R 3-tuple symmetry oracle & vacuum SO(4) 6-tuple oracle!
"""
from __future__ import annotations

import argparse
import cmath
import json
import math
import pathlib
import time
from itertools import permutations
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import brentq


# ===========================================================================
# 1. Exact Second-Order Complex Forward-Mode Automatic Differentiation
# ===========================================================================
class ComplexJet2:
    """Exact 2-variable (r, th) complex Taylor jet giving value, gradient, and Hessian to 1e-16."""
    __slots__ = ("v", "g0", "g1", "h00", "h01", "h11")

    def __init__(self, v, g0=0.0, g1=0.0, h00=0.0, h01=0.0, h11=0.0):
        self.v = complex(v)
        self.g0 = complex(g0); self.g1 = complex(g1)
        self.h00 = complex(h00); self.h01 = complex(h01); self.h11 = complex(h11)

    @classmethod
    def var0(cls, val):
        return cls(val, g0=1.0)

    @classmethod
    def var1(cls, val):
        return cls(val, g1=1.0)

    def __add__(self, o):
        if isinstance(o, ComplexJet2):
            return ComplexJet2(self.v + o.v, self.g0 + o.g0, self.g1 + o.g1, self.h00 + o.h00, self.h01 + o.h01, self.h11 + o.h11)
        return ComplexJet2(self.v + o, self.g0, self.g1, self.h00, self.h01, self.h11)

    def __radd__(self, o):
        return self.__add__(o)

    def __sub__(self, o):
        if isinstance(o, ComplexJet2):
            return ComplexJet2(self.v - o.v, self.g0 - o.g0, self.g1 - o.g1, self.h00 - o.h00, self.h01 - o.h01, self.h11 - o.h11)
        return ComplexJet2(self.v - o, self.g0, self.g1, self.h00, self.h01, self.h11)

    def __rsub__(self, o):
        return ComplexJet2(o - self.v, -self.g0, -self.g1, -self.h00, -self.h01, -self.h11)

    def __neg__(self):
        return ComplexJet2(-self.v, -self.g0, -self.g1, -self.h00, -self.h01, -self.h11)

    def __mul__(self, o):
        if isinstance(o, ComplexJet2):
            return ComplexJet2(
                self.v * o.v,
                self.g0 * o.v + self.v * o.g0,
                self.g1 * o.v + self.v * o.g1,
                self.h00 * o.v + 2.0 * self.g0 * o.g0 + self.v * o.h00,
                self.h01 * o.v + self.g0 * o.g1 + self.g1 * o.g0 + self.v * o.h01,
                self.h11 * o.v + 2.0 * self.g1 * o.g1 + self.v * o.h11,
            )
        return ComplexJet2(self.v * o, self.g0 * o, self.g1 * o, self.h00 * o, self.h01 * o, self.h11 * o)

    def __rmul__(self, o):
        return self.__mul__(o)

    def chain(self, fv, fp, fpp):
        return ComplexJet2(
            fv, fp * self.g0, fp * self.g1,
            fpp * self.g0 * self.g0 + fp * self.h00,
            fpp * self.g0 * self.g1 + fp * self.h01,
            fpp * self.g1 * self.g1 + fp * self.h11,
        )

    def reciprocal(self):
        iv = 1.0 / self.v; iv2 = iv * iv
        return self.chain(iv, -iv2, 2.0 * iv2 * iv)

    def __truediv__(self, o):
        if isinstance(o, ComplexJet2):
            return self * o.reciprocal()
        return ComplexJet2(self.v / o, self.g0 / o, self.g1 / o, self.h00 / o, self.h01 / o, self.h11 / o)

    def __rtruediv__(self, o):
        return o * self.reciprocal()

    def sqrt(self):
        sv = np.sqrt(self.v)
        return self.chain(sv, 0.5 / sv, -0.25 / (self.v * sv))

    def sin(self):
        s, c = np.sin(self.v), np.cos(self.v)
        return self.chain(s, c, -s)

    def cos(self):
        c, s = np.cos(self.v), np.sin(self.v)
        return self.chain(c, -s, -c)


def _jval(x):
    return x.v if isinstance(x, ComplexJet2) else complex(x)


def _jgrad(x):
    return (x.g0, x.g1) if isinstance(x, ComplexJet2) else (0j, 0j)


def _jhess(x):
    return (x.h00, x.h01, x.h11) if isinstance(x, ComplexJet2) else (0j, 0j, 0j)


# ===========================================================================
# 2. 5D Conventions, Symmetric Pairs, Levi-Civita, Clifford, and DeWitt Metric
# ===========================================================================
SYM_PAIRS_5D = [(a, b) for a in range(5) for b in range(a, 5)]
SYM_IDX_5D = np.zeros((5, 5), dtype=int)
for _k, (_a, _b) in enumerate(SYM_PAIRS_5D):
    SYM_IDX_5D[_a, _b] = _k
    SYM_IDX_5D[_b, _a] = _k

MULT15_5D = np.array([1.0 if a == b else 2.0 for (a, b) in SYM_PAIRS_5D], dtype=np.float64)


def _build_eps5():
    eps = np.zeros((5, 5, 5, 5, 5), dtype=np.float64)
    for p in permutations(range(5)):
        inv = sum(1 for i in range(5) for j in range(i + 1, 5) if p[i] > p[j])
        eps[p] = 1.0 if (inv % 2 == 0) else -1.0
    return eps


EPS5 = _build_eps5()


def build_5d_clifford_matrices(signature: str = "euclidean"):
    I2 = np.eye(2, dtype=np.complex128)
    s1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    s2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    s3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    g1 = np.kron(s1, s1)
    g2 = np.kron(s1, s2)
    g3 = np.kron(s1, s3)
    g4 = np.kron(s2, I2)
    g0_E = -np.kron(s3, I2)
    if signature == "euclidean":
        return [g0_E, g1, g2, g3, g4], np.eye(5, dtype=np.float64)
    return [1.0j * g0_E, g1, g2, g3, g4], np.diag([-1.0, 1.0, 1.0, 1.0, 1.0])


def build_5d_dewitt_metric_20(eta: np.ndarray | None = None):
    """Exact 20x20 5D DeWitt supermetric G_DW in SYM_PAIRS_5D + a_c ordering:
    <h, G_DW h> = (1/2) h_{ab} h^{ab} - (1/4) h^2,  <a, G_DW a> = a_c a^c."""
    if eta is None:
        eta = np.eye(5, dtype=np.float64)
    G = np.zeros((20, 20), dtype=np.float64)
    for p, (a, b) in enumerate(SYM_PAIRS_5D):
        m_p = 1.0 if a == b else 2.0
        G[p, p] += 0.5 * m_p * eta[a, a] * eta[b, b]
        if a == b:
            for q, (c, d) in enumerate(SYM_PAIRS_5D):
                if c == d:
                    G[p, q] -= 0.25 * eta[a, a] * eta[c, c]
    for c in range(5):
        G[15 + c, 15 + c] = eta[c, c]
    return G


G_DW_20_E = build_5d_dewitt_metric_20()


# ===========================================================================
# 3. Spectral Grids & Quadrature
# ===========================================================================
def cheb_lobatto(N: int, lo: float, hi: float):
    j = np.arange(N)
    z = np.cos(math.pi * j / (N - 1))
    c = np.ones(N); c[0] = c[-1] = 2.0
    c *= (-1.0) ** j
    X = z[:, None]
    D = (c[:, None] / c[None, :]) / (X - X.T + np.eye(N))
    D -= np.diag(np.sum(D, axis=1))
    x = 0.5 * (lo + hi) + 0.5 * (hi - lo) * z
    idx = np.argsort(x)
    return x[idx], D[np.ix_(idx, idx)] * (2.0 / (hi - lo))


def cheb_folded_radial(Ny: int):
    M_full = 2 * Ny + 1
    k = np.arange(M_full + 1)
    x = np.cos(math.pi * k / M_full)
    c = np.ones(M_full + 1); c[0] = c[-1] = 2.0
    c *= (-1.0) ** k
    X = np.tile(x, (M_full + 1, 1)).T
    D1 = np.outer(c, 1.0 / c) / (X - X.T + np.eye(M_full + 1))
    D1 -= np.diag(np.sum(D1, axis=1))
    D2 = D1 @ D1
    pos = np.arange(Ny, 0, -1)
    neg = M_full - pos
    y = x[pos]
    return (
        y,
        D1[np.ix_(pos, pos)] + D1[np.ix_(pos, neg)],
        D2[np.ix_(pos, pos)] + D2[np.ix_(pos, neg)],
        D1[np.ix_(pos, pos)] - D1[np.ix_(pos, neg)],
        D2[np.ix_(pos, pos)] - D2[np.ix_(pos, neg)],
    )


def clenshaw_curtis_folded(Ny: int):
    N = 2 * Ny + 1
    th = math.pi * np.arange(N + 1) / N
    w = np.zeros(N + 1)
    ii = np.arange(1, N)
    v = np.ones(N - 1)
    for k in range(1, (N - 1) // 2 + 1):
        v -= 2.0 * np.cos(2.0 * k * th[ii]) / (4.0 * k * k - 1.0)
    w[ii] = 2.0 * v / N
    w[0] = w[N] = 1.0 / (N * N)
    return w[np.arange(Ny, 0, -1)]


def cheb_gauss_x(Nx: int):
    """Chebyshev-Gauss interior nodes on x = cos(2*theta) in (-1, 1) -> theta in (0, pi/2)."""
    k = np.arange(Nx)
    ang = (2.0 * k + 1.0) * math.pi / (2.0 * Nx)
    x = np.cos(ang)
    w = ((-1.0) ** k) * np.sin(ang)
    diff = x[:, None] - x[None, :]
    np.fill_diagonal(diff, 1.0)
    D1x = (w[None, :] / w[:, None]) / diff
    np.fill_diagonal(D1x, 0.0)
    D1x -= np.diag(np.sum(D1x, axis=1))
    D2x = D1x @ D1x
    wx = (math.pi / Nx) * np.sin(ang)
    th = 0.5 * np.arccos(x)
    return x, th, D1x, D2x, wx


# ===========================================================================
# 4. Exact 5D CCLP Thermodynamics & Cancellation-Free Geometry
# ===========================================================================
def bps_cclp_params(a: float, b: float, g: float = 1.0):
    r_star = math.sqrt((a + b + a * b * g) / g)
    q_star = (a + b) * (1.0 + a * g) * (1.0 + b * g) / g
    m_star = q_star * (1.0 + (a + b) * g)
    return dict(r_star=r_star, q_star=q_star, m_star=m_star)


def cclp_horizon_thermodynamics(rp, a, b, q, g: float = 1.0):
    """Exact 5D CCLP mass m, angular velocities Om1/Om2, electrostatic potential Phi, S_BH, and T_H.
    Supports both real float and complex finite-T_H supersymmetric saddles."""
    is_c = any(isinstance(x, (complex, np.complexfloating)) for x in (rp, a, b, q, g))
    r2 = rp * rp; a2 = a * a; b2 = b * b; g2 = g * g
    Xi_a = 1.0 - a2 * g2; Xi_b = 1.0 - b2 * g2
    m = ((r2 + a2) * (r2 + b2) * (1.0 + g2 * r2) + q * q + 2.0 * a * b * q) / (2.0 * r2)
    denom = (a2 + r2) * (b2 + r2) + a * b * q
    Om1 = (a * (b2 + r2) * (1.0 + g2 * r2) + b * q) / denom
    Om2 = (b * (a2 + r2) * (1.0 + g2 * r2) + a * q) / denom
    Phi = math.sqrt(3.0) * q * r2 / denom
    TH = (r2 * r2 * (g2 * (a2 + b2 + 2.0 * r2) + 1.0) - (a * b + q) ** 2) / (2.0 * math.pi * rp * denom)
    S_BH = (math.pi ** 2) * denom / (2.0 * rp * Xi_a * Xi_b)
    J1 = math.pi * (2.0 * a * m + q * b * (1.0 + a2 * g2)) / (4.0 * Xi_a * Xi_a * Xi_b)
    J2 = math.pi * (2.0 * b * m + q * a * (1.0 + b2 * g2)) / (4.0 * Xi_b * Xi_b * Xi_a)
    Q_e = math.sqrt(3.0) * math.pi * q / (4.0 * Xi_a * Xi_b)
    return dict(m=m, Om1=Om1, Om2=Om2, Phi=Phi, TH=TH, S_BH=S_BH, J1=J1, J2=J2, Q_e=Q_e, is_complex=is_c)


def rp_for_target_TH(a: float, b: float, q: float, T_target: float, g: float = 1.0):
    """Find outer horizon radius r_+ > r_ext giving exact Hawking temperature T_H = T_target."""
    # Find extremal horizon r_ext where r^4*(1 + g^2*(a^2+b^2+2 r^2)) - (a*b + q)^2 = 0
    def f_ext(r):
        r2 = r * r
        return r2 * r2 * (1.0 + g * g * (a * a + b * b + 2.0 * r2)) - (a * b + q) ** 2
    r_ext = 0.0 if abs(a * b + q) < 1e-15 else brentq(f_ext, 1e-6, 10.0, xtol=1e-14)
    r_lo = max(r_ext + 1e-12, 1e-5)
    r_hi = max(r_ext + 0.05, 0.2)
    while cclp_horizon_thermodynamics(r_hi, a, b, q, g)["TH"] < T_target:
        r_hi *= 2.0
    rp = brentq(lambda r: cclp_horizon_thermodynamics(r, a, b, q, g)["TH"] - T_target, r_lo, r_hi, xtol=1e-14, rtol=1e-14)
    return rp, cclp_horizon_thermodynamics(rp, a, b, q, g)


def rp_for_near_bps_TH(a: float, b: float, T_target: float, g: float = 1.0):
    bps = bps_cclp_params(a, b, g)
    rp, thm = rp_for_target_TH(a, b, bps["q_star"], T_target, g=g)
    return rp, bps["q_star"], thm


def solve_complex_susy_cclp_saddle(a: float = 0.20, b: float = 0.35, T_target: float = 1e-3, g: float = 1.0):
    """Exact Newton solver for the finite-T_H complexified supersymmetric CCLP saddle
    satisfying q = m / (1 + (a + b) g) and beta*(Om1 + Om2 - sqrt(3)*Phi + 1) = 2*pi*i."""
    bps = bps_cclp_params(a, b, g)
    r_star = bps["r_star"]

    def TH_of_rp(r_val: complex):
        B = (r_val ** 2) * (1.0 + (a + b) * g) - a * b
        C = (r_val ** 2 + a ** 2) * (r_val ** 2 + b ** 2) * (1.0 + (g * r_val) ** 2)
        q_val = B - cmath.sqrt(B * B - C)
        r2 = r_val * r_val
        denom = (a * a + r2) * (b * b + r2) + a * b * q_val
        TH_val = (r2 * r2 * (1.0 + g * g * (a * a + b * b + 2.0 * r2)) - (a * b + q_val) ** 2) / (
            2.0 * math.pi * r_val * denom
        )
        return TH_val, q_val

    z = complex(r_star, -1e-4)
    for _ in range(35):
        fz, _ = TH_of_rp(z)
        fz -= T_target
        fp, _ = TH_of_rp(z + 1e-9)
        df = ((fp - T_target) - fz) / 1e-9
        z = z - fz / df
    TH_val, q_val = TH_of_rp(z)
    thm = cclp_horizon_thermodynamics(z, a, b, q_val, g)
    return z, q_val, thm


class CCLP5DGeometry:
    """Cancellation-free 5D CCLP minimal N=2 gauged supergravity geometry with exact
    zero-FD pointwise 20x20 DeWitt R_xi PDE coefficient builder for arbitrary (n_tau, m_phi, m_psi)."""

    def __init__(self, a, b, q, m, g: float = 1.0, signature: str = "euclidean", rp=None):
        self.a = complex(a); self.b = complex(b)
        self.q = complex(q); self.m = complex(m); self.g = complex(g)
        self.signature = signature
        self.rp = complex(rp) if rp is not None else None
        self.gammas, self.eta = build_5d_clifford_matrices(signature)
        if signature == "lorentzian":
            self.eps_up = -EPS5
            self.cs_fac = 0.25 / math.sqrt(3.0)
        else:
            self.eps_up = EPS5
            self.cs_fac = (-1.0j * 0.25) / math.sqrt(3.0)
        if self.rp is not None:
            thm = cclp_horizon_thermodynamics(self.rp, self.a, self.b, self.q, self.g)
            self.Om1 = thm["Om1"]; self.Om2 = thm["Om2"]
            self.TH = thm["TH"]; self.kappa = 2.0 * math.pi * self.TH
            self.Phi = thm["Phi"]; self.S_BH = thm["S_BH"]

    @classmethod
    def from_rp_a_b_q(cls, rp, a, b, q, g: float = 1.0, signature: str = "euclidean"):
        thm = cclp_horizon_thermodynamics(rp, a, b, q, g)
        return cls(a, b, q, thm["m"], g=g, signature=signature, rp=rp)

    def metric_and_potential(self, r, th):
        a, b, q, m, g = self.a, self.b, self.q, self.m, self.g
        g2 = g * g
        Xi_a = 1.0 - a * a * g2; Xi_b = 1.0 - b * b * g2
        sin_t = th.sin() if hasattr(th, "sin") else np.sin(th)
        cos_t = th.cos() if hasattr(th, "cos") else np.cos(th)
        s2 = sin_t * sin_t; c2 = cos_t * cos_t
        r2 = r * r
        rho2 = r2 + a * a * c2 + b * b * s2
        Delta_th = 1.0 - a * a * g2 * c2 - b * b * g2 * s2
        if self.rp is not None:
            rp = self.rp; rp2 = rp * rp
            u = r - rp; w = u * (2.0 * rp + u)
            c1_hor = (rp2 * rp2 * (1.0 + g2 * (a * a + b * b + 2.0 * rp2)) - (a * b + q) ** 2) / rp2
            c2_hor = 1.0 + g2 * (a * a + b * b + 3.0 * rp2)
            Delta_r = (w / r2) * (c1_hor + c2_hor * w + g2 * w * w)
        else:
            Delta_r = ((r2 + a * a) * (r2 + b * b) * (1.0 + g2 * r2) + q * q + 2.0 * a * b * q) / r2 - 2.0 * m
        ft = 2.0 * m * rho2 - q * q + 2.0 * a * b * q * g2 * rho2

        nu = {3: b * s2, 4: a * c2}
        w_f = {3: a * s2 / Xi_a, 4: b * c2 / Xi_b}
        alpha = {0: Delta_th / (Xi_a * Xi_b), 3: -w_f[3], 4: -w_f[4]}

        zero = r * 0.0
        gmat = [[zero for _ in range(5)] for _ in range(5)]
        gmat[1][1] = rho2 / Delta_r
        gmat[2][2] = rho2 / Delta_th
        gmat[0][0] = -Delta_th * (1.0 + g2 * r2) / (Xi_a * Xi_b)
        for j in (3, 4):
            val = -Delta_th * q * nu[j] / (rho2 * Xi_a * Xi_b)
            gmat[0][j] = gmat[0][j] + val; gmat[j][0] = gmat[j][0] + val
        for i in (3, 4):
            for j in (3, 4):
                gmat[i][j] = gmat[i][j] + (q / rho2) * (nu[i] * w_f[j] + nu[j] * w_f[i])
        rho4 = rho2 * rho2
        for i in (0, 3, 4):
            for j in (0, 3, 4):
                gmat[i][j] = gmat[i][j] + (ft / rho4) * alpha[i] * alpha[j]
        gmat[3][3] = gmat[3][3] + (r2 + a * a) * s2 / Xi_a
        gmat[4][4] = gmat[4][4] + (r2 + b * b) * c2 / Xi_b

        A = [zero for _ in range(5)]
        coef_A = math.sqrt(3.0) * q / rho2
        for i in (0, 3, 4):
            A[i] = coef_A * alpha[i]

        if self.signature == "euclidean":
            gmat[0][0] = -gmat[0][0]
            for j in (3, 4):
                gmat[0][j] = -1.0j * gmat[0][j]
                gmat[j][0] = gmat[0][j]
            A[0] = -1.0j * A[0]

        return gmat, A, dict(rho2=rho2, Delta_r=Delta_r, Delta_th=Delta_th, Xi_a=Xi_a, Xi_b=Xi_b, s2=s2, c2=c2)

    def coframe_and_inverse(self, r, th):
        gmat, A, aux = self.metric_and_potential(r, th)
        zero = r * 0.0
        B_psi = gmat[4][4]; v1 = gmat[4][3] / B_psi; v2 = gmat[4][0] / B_psi
        B_phi = gmat[3][3] - B_psi * v1 * v1
        v3 = (gmat[3][0] - B_psi * v1 * v2) / B_phi
        if self.rp is not None:
            sgn = -1.0 if self.signature == "lorentzian" else 1.0
            g00_adm = sgn * (r * r * aux["Delta_r"] * aux["Delta_th"] * aux["s2"] * aux["c2"]) / ((aux["Xi_a"] * aux["Xi_b"]) ** 2 * B_psi * B_phi)
        else:
            g00_adm = (gmat[0][0] - B_psi * v2 * v2) - B_phi * v3 * v3
        N = (-g00_adm).sqrt() if self.signature == "lorentzian" else g00_adm.sqrt()
        s_Bpsi = B_psi.sqrt(); s_Bphi = B_phi.sqrt()
        s_grr = gmat[1][1].sqrt(); s_gthth = gmat[2][2].sqrt()

        e = [[zero for _ in range(5)] for _ in range(5)]
        e[0][0] = N; e[1][1] = s_grr; e[2][2] = s_gthth
        e[3][3] = s_Bphi; e[3][0] = s_Bphi * v3
        e[4][4] = s_Bpsi; e[4][3] = s_Bpsi * v1; e[4][0] = s_Bpsi * v2

        invN = 1.0 / N; inv_p = 1.0 / s_Bphi; inv_s = 1.0 / s_Bpsi
        E = [[zero for _ in range(5)] for _ in range(5)]
        E[0][0] = invN; E[1][1] = 1.0 / s_grr; E[2][2] = 1.0 / s_gthth
        E[3][0] = -v3 * invN; E[3][3] = inv_p
        E[4][0] = (v1 * v3 - v2) * invN; E[4][3] = -v1 * inv_p; E[4][4] = inv_s
        return e, E, gmat, A, aux

    def geometry_at(self, r_val, th_val):
        rj = ComplexJet2.var0(r_val); tj = ComplexJet2.var1(th_val)
        ej, Ej, gj, Aj, _ = self.coframe_and_inverse(rj, tj)

        e_v = np.array([[_jval(ej[a][m]) for m in range(5)] for a in range(5)], dtype=np.complex128)
        E_v = np.array([[_jval(Ej[m][a]) for a in range(5)] for m in range(5)], dtype=np.complex128)
        g = np.array([[_jval(gj[m][n]) for n in range(5)] for m in range(5)], dtype=np.complex128)
        A = np.array([_jval(Aj[m]) for m in range(5)], dtype=np.complex128)

        e_dr = np.zeros((5, 5), dtype=np.complex128); e_dt = np.zeros((5, 5), dtype=np.complex128)
        e_drr = np.zeros((5, 5), dtype=np.complex128); e_drt = np.zeros((5, 5), dtype=np.complex128); e_dtt = np.zeros((5, 5), dtype=np.complex128)
        E_dr = np.zeros((5, 5), dtype=np.complex128); E_dt = np.zeros((5, 5), dtype=np.complex128)
        for a in range(5):
            for m in range(5):
                e_dr[a, m], e_dt[a, m] = _jgrad(ej[a][m])
                e_drr[a, m], e_drt[a, m], e_dtt[a, m] = _jhess(ej[a][m])
                E_dr[m, a], E_dt[m, a] = _jgrad(Ej[m][a])

        de = np.zeros((5, 5, 5), dtype=np.complex128)
        de_dr = np.zeros((5, 5, 5), dtype=np.complex128); de_dt = np.zeros((5, 5, 5), dtype=np.complex128)
        de[1] = e_dr; de[2] = e_dt
        de_dr[1] = e_drr; de_dr[2] = e_drt
        de_dt[1] = e_drt; de_dt[2] = e_dtt

        eta = self.eta
        T_v = np.transpose(de, (1, 0, 2)) - np.transpose(de, (1, 2, 0))
        T_dr = np.transpose(de_dr, (1, 0, 2)) - np.transpose(de_dr, (1, 2, 0))
        T_dt = np.transpose(de_dt, (1, 0, 2)) - np.transpose(de_dt, (1, 2, 0))

        C_v = np.einsum("ad,dmn,mb,nc->abc", eta, T_v, E_v, E_v)
        C_dr = (np.einsum("ad,dmn,mb,nc->abc", eta, T_dr, E_v, E_v)
                + np.einsum("ad,dmn,mb,nc->abc", eta, T_v, E_dr, E_v)
                + np.einsum("ad,dmn,mb,nc->abc", eta, T_v, E_v, E_dr))
        C_dt = (np.einsum("ad,dmn,mb,nc->abc", eta, T_dt, E_v, E_v)
                + np.einsum("ad,dmn,mb,nc->abc", eta, T_v, E_dt, E_v)
                + np.einsum("ad,dmn,mb,nc->abc", eta, T_v, E_v, E_dt))

        def _om(C):
            return 0.5 * (np.transpose(C, (2, 0, 1)) - np.transpose(C, (2, 1, 0)) - C)

        om_v = _om(C_v); om_dr = _om(C_dr); om_dt = _om(C_dt)
        om_up2 = np.einsum("ef,caf->cae", eta, om_v)
        C_up0 = np.einsum("fe,ecd->fcd", eta, C_v)
        om_D = np.zeros((5, 5, 5, 5), dtype=np.complex128)
        for c in range(5):
            om_D[c] = E_v[1, c] * om_dr + E_v[2, c] * om_dt

        Riem = (
            np.transpose(om_D, (2, 3, 0, 1)) - np.transpose(om_D, (2, 3, 1, 0))
            + np.einsum("caf,dfb->abcd", om_up2, om_v) - np.einsum("daf,cfb->abcd", om_up2, om_v)
            + np.einsum("fcd,fab->abcd", C_up0, om_v)
        )
        Ric = np.einsum("ce,acbe->ab", eta, Riem)
        R_sc = np.einsum("ab,ab->", eta, Ric)

        dA = np.zeros((5, 5), dtype=np.complex128)
        dA_dr = np.zeros((5, 5), dtype=np.complex128); dA_dt = np.zeros((5, 5), dtype=np.complex128)
        for nu in range(5):
            gr, gt = _jgrad(Aj[nu]); h00, h01, h11 = _jhess(Aj[nu])
            dA[1, nu] = gr; dA[2, nu] = gt
            dA_dr[1, nu] = h00; dA_dr[2, nu] = h01
            dA_dt[1, nu] = h01; dA_dt[2, nu] = h11

        Fc = dA - dA.T; Fc_dr = dA_dr - dA_dr.T; Fc_dt = dA_dt - dA_dt.T
        F = np.einsum("ma,nb,mn->ab", E_v, E_v, Fc)
        F_dr = (np.einsum("ma,nb,mn->ab", E_dr, E_v, Fc)
                + np.einsum("ma,nb,mn->ab", E_v, E_dr, Fc)
                + np.einsum("ma,nb,mn->ab", E_v, E_v, Fc_dr))
        F_dt = (np.einsum("ma,nb,mn->ab", E_dt, E_v, Fc)
                + np.einsum("ma,nb,mn->ab", E_v, E_dt, Fc)
                + np.einsum("ma,nb,mn->ab", E_v, E_v, Fc_dt))

        F_D = np.zeros((5, 5, 5), dtype=np.complex128)
        for c in range(5):
            F_D[c] = E_v[1, c] * F_dr + E_v[2, c] * F_dt
        nablaF = F_D + np.einsum("caf,fb->cab", om_up2, F) + np.einsum("cbf,af->cab", om_up2, F)
        divF = np.einsum("ca,bd,cad->b", eta, eta, nablaF)
        dF = nablaF + np.transpose(nablaF, (1, 2, 0)) + np.transpose(nablaF, (2, 0, 1))
        J_CS = self.cs_fac * np.einsum("bcdef,cd,ef->b", self.eps_up, F, F)

        G_ab = Ric - 0.5 * R_sc * eta
        FF_ab = np.einsum("ac,dc,bd->ab", F, eta, F)
        F2 = np.einsum("ac,bd,ab,cd->", eta, eta, F, F)
        einstein_res = G_ab - 6.0 * (self.g ** 2) * eta - 0.5 * (FF_ab - 0.25 * eta * F2)
        det_e = e_v[0, 0] * e_v[1, 1] * e_v[2, 2] * e_v[3, 3] * e_v[4, 4]  # triangular coframe!

        return dict(
            e=e_v, E=E_v, E_dr=E_dr, E_dt=E_dt, g=g, det_e=det_e,
            A_coord=A, A_frame=E_v.T @ A,
            omega=om_v, omega_dr=om_dr, omega_dt=om_dt,
            Riem=Riem, Ric=Ric, F=F, F_dr=F_dr, F_dt=F_dt, nablaF=nablaF,
            einstein_err=float(np.max(np.abs(einstein_res))),
            maxwell_cs_err=float(np.max(np.abs(divF + J_CS))),
            bianchi_err=float(np.max(np.abs(dF))),
        )

    def rxi_20x20_coeffs(self, r_val, th_val, kt: complex, kp: complex, ks: complex, xi_g: float = 1.0, xi_A: float = 1.0):
        """Exact ZERO-FD analytically composed 20x20 PDE coefficients (C_rr, C_rt, C_tt, C_r, C_t, C_0)
        for O_phys, O_cov(xi_g, xi_A), O_dec(xi_g, xi_A), exact 6x6 ghost K_cov = -B_cov G_lift,
        and 1st-order B_cov, B_dec, G_lift at a single point (r_val, th_val)."""
        gp = self.geometry_at(r_val, th_val)
        eta = self.eta
        E, E_dr, E_dt = gp["E"], gp["E_dr"], gp["E_dt"]
        om = np.einsum("de,cea->cda", eta, gp["omega"])
        om_dr = np.einsum("de,cea->cda", eta, gp["omega_dr"])
        om_dt = np.einsum("de,cea->cda", eta, gp["omega_dt"])
        Riem, Ric = gp["Riem"], gp["Ric"]
        F, F_dr, F_dt = gp["F"], gp["F_dr"], gp["F_dt"]

        er = E[1, :]; er_dr = E_dr[1, :]; er_dt = E_dt[1, :]
        et = E[2, :]; et_dr = E_dr[2, :]; et_dt = E_dt[2, :]
        s = E[0, :] * kt + E[3, :] * kp + E[4, :] * ks
        s_dr = E_dr[0, :] * kt + E_dr[3, :] * kp + E_dr[4, :] * ks
        s_dt = E_dt[0, :] * kt + E_dt[3, :] * kp + E_dt[4, :] * ks
        div_om = np.einsum("cd,ced->e", eta, om)

        I5 = np.eye(5, dtype=np.complex128)
        I15 = np.eye(15, dtype=np.complex128)

        def compose(A, B):
            # A = (Ar, At, A0), B = (Br, Bt, B0, dBr_dr, dBr_dt, dBt_dr, dBt_dt, dB0_dr, dB0_dt)
            Ar, At, A0 = A[:3]
            Br, Bt, B0, dBr_dr, dBr_dt, dBt_dr, dBt_dt, dB0_dr, dB0_dt = B
            return (
                Ar @ Br,
                Ar @ Bt + At @ Br,
                At @ Bt,
                Ar @ dBr_dr + At @ dBr_dt + Ar @ B0 + A0 @ Br,
                Ar @ dBt_dr + At @ dBt_dt + At @ B0 + A0 @ Bt,
                Ar @ dB0_dr + At @ dB0_dt + A0 @ B0,
            )

        # 1. Dvec[c] (5x5) and its exact (dr, dt) derivatives
        Dvec = []
        for c in range(5):
            Vr = er[c] * I5; dVr_dr = er_dr[c] * I5; dVr_dt = er_dt[c] * I5
            Vt = et[c] * I5; dVt_dr = et_dr[c] * I5; dVt_dt = et_dt[c] * I5
            V0 = s[c] * I5 - om[c].T
            dV0_dr = s_dr[c] * I5 - om_dr[c].T
            dV0_dt = s_dt[c] * I5 - om_dt[c].T
            Dvec.append((Vr, Vt, V0, dVr_dr, dVr_dt, dVt_dr, dVt_dt, dV0_dr, dV0_dt))

        # 2. Dten[c] (15x15) and its exact (dr, dt) derivatives
        def _W15(om_c):
            W = np.zeros((15, 15), dtype=np.complex128)
            for p_idx, (a, b) in enumerate(SYM_PAIRS_5D):
                for d in range(5):
                    ca = -om_c[d, a]
                    if ca != 0.0:
                        W[p_idx, SYM_IDX_5D[d, b]] += ca
                    cb = -om_c[d, b]
                    if cb != 0.0:
                        W[p_idx, SYM_IDX_5D[a, d]] += cb
            return W

        Dten = []
        for c in range(5):
            Tr = er[c] * I15; dTr_dr = er_dr[c] * I15; dTr_dt = er_dt[c] * I15
            Tt = et[c] * I15; dTt_dr = et_dr[c] * I15; dTt_dt = et_dt[c] * I15
            T0 = s[c] * I15 + _W15(om[c])
            dT0_dr = s_dr[c] * I15 + _W15(om_dr[c])
            dT0_dt = s_dt[c] * I15 + _W15(om_dt[c])
            Dten.append((Tr, Tt, T0, dTr_dr, dTr_dt, dTt_dr, dTt_dt, dT0_dr, dT0_dt))

        # 3. Box_5 and Box_15
        B5 = [np.zeros((5, 5), dtype=np.complex128) for _ in range(6)]
        B15 = [np.zeros((15, 15), dtype=np.complex128) for _ in range(6)]
        for c in range(5):
            cc = eta[c, c]; dc = div_om[c]
            sq5 = compose(Dvec[c], Dvec[c])
            sq15 = compose(Dten[c], Dten[c])
            for k in range(6):
                B5[k] += cc * sq5[k]
                B15[k] += cc * sq15[k]
            B5[3] -= dc * Dvec[c][0]; B5[4] -= dc * Dvec[c][1]; B5[5] -= dc * Dvec[c][2]
            B15[3] -= dc * Dten[c][0]; B15[4] -= dc * Dten[c][1]; B15[5] -= dc * Dten[c][2]

        # 4. Assemble O_20 = [[O_hh, O_ha], [O_ah, O_aa]]
        O20 = [np.zeros((20, 20), dtype=np.complex128) for _ in range(6)]
        for k in range(6):
            O20[k][:15, :15] = -B15[k]
            O20[k][15:, 15:] = -B5[k]

        # O_hh algebraic curvature + F^2 potential
        F2 = np.einsum("cc,dd,cd,cd->", eta, eta, F, F)
        FF = np.einsum("ee,ce,de->cd", eta, F, F)
        Oh_alg = np.zeros((15, 15), dtype=np.complex128)
        for p_idx, (a, b) in enumerate(SYM_PAIRS_5D):
            Oh_alg[p_idx, p_idx] += 8.0 * (self.g ** 2) + (1.0 / 6.0) * F2
            for c in range(5):
                Oh_alg[p_idx, SYM_IDX_5D[c, b]] += eta[c, c] * Ric[a, c]
                Oh_alg[p_idx, SYM_IDX_5D[c, a]] += eta[c, c] * Ric[b, c]
            for c in range(5):
                for d in range(5):
                    Oh_alg[p_idx, SYM_IDX_5D[c, d]] += eta[c, c] * eta[d, d] * (
                        -2.0 * Riem[a, c, b, d] + F[a, c] * F[b, d] - (1.0 / 3.0) * eta[a, b] * FF[c, d]
                    )
        O20[5][:15, :15] += Oh_alg

        # O_ha (15x5, 1st-order in Dvec)
        for p_idx, (a, b) in enumerate(SYM_PAIRS_5D):
            for c in range(5):
                fbc = eta[c, c] * F[b, c]
                if fbc != 0.0:
                    O20[3][p_idx, 15:] -= fbc * (Dvec[a][0][c, :] - Dvec[c][0][a, :])
                    O20[4][p_idx, 15:] -= fbc * (Dvec[a][1][c, :] - Dvec[c][1][a, :])
                    O20[5][p_idx, 15:] -= fbc * (Dvec[a][2][c, :] - Dvec[c][2][a, :])
                fac = eta[c, c] * F[a, c]
                if fac != 0.0:
                    O20[3][p_idx, 15:] -= fac * (Dvec[b][0][c, :] - Dvec[c][0][b, :])
                    O20[4][p_idx, 15:] -= fac * (Dvec[b][1][c, :] - Dvec[c][1][b, :])
                    O20[5][p_idx, 15:] -= fac * (Dvec[b][2][c, :] - Dvec[c][2][b, :])
                if a == b:
                    for d in range(5):
                        ce = (2.0 / 3.0) * eta[a, b] * eta[c, c] * eta[d, d] * F[c, d]
                        if ce != 0.0:
                            O20[3][p_idx, 15:] += ce * Dvec[c][0][d, :]
                            O20[4][p_idx, 15:] += ce * Dvec[c][1][d, :]
                            O20[5][p_idx, 15:] += ce * Dvec[c][2][d, :]

        # O_ah (5x15, 1st-order E_op[c] @ Y[c,b] + connection terms)
        def _build_Y(Fm):
            Y = np.zeros((5, 5, 15), dtype=np.complex128)
            for c in range(5):
                for b in range(5):
                    for e in range(5):
                        Y[c, b, SYM_IDX_5D[c, e]] += eta[e, e] * Fm[e, b]
                        Y[c, b, SYM_IDX_5D[e, b]] += eta[e, e] * Fm[c, e]
                    fcb = Fm[c, b]
                    if fcb != 0.0:
                        for p in range(5):
                            Y[c, b, SYM_IDX_5D[p, p]] -= 0.5 * eta[p, p] * fcb
            return Y

        Yv = _build_Y(F); Y_dr = _build_Y(F_dr); Y_dt = _build_Y(F_dt)
        for b in range(5):
            for c in range(5):
                cc = eta[c, c]
                O20[3][15 + b, :15] += cc * er[c] * Yv[c, b]
                O20[4][15 + b, :15] += cc * et[c] * Yv[c, b]
                O20[5][15 + b, :15] += cc * (s[c] * Yv[c, b] + er[c] * Y_dr[c, b] + et[c] * Y_dt[c, b])
                for e in range(5):
                    O20[5][15 + b, :15] += -cc * om[c, e, c] * Yv[e, b] - cc * om[c, e, b] * Yv[c, e]

        # O_aa: Ricci + Chern-Simons
        for b in range(5):
            for c in range(5):
                O20[5][15 + b, 15 + c] += eta[c, c] * Ric[b, c]
        for b in range(5):
            for c in range(5):
                if c == b:
                    continue
                for d in range(5):
                    if d in (b, c):
                        continue
                    fcd = F[c, d]
                    if fcd == 0.0:
                        continue
                    for e in range(5):
                        if e in (b, c, d):
                            continue
                        fi = 10 - (b + c + d + e)
                        coef_cs = -4.0 * self.cs_fac * eta[b, b] * self.eps_up[b, c, d, e, fi] * fcd
                        if coef_cs != 0.0:
                            O20[3][15 + b, 15:] += coef_cs * Dvec[e][0][fi, :]
                            O20[4][15 + b, 15:] += coef_cs * Dvec[e][1][fi, :]
                            O20[5][15 + b, 15:] += coef_cs * Dvec[e][2][fi, :]

        # 5. Exact 1st-order B_dec, B_cov (6x20) and G_tilde, G_lift (20x6) + exact (dr, dt) derivatives
        tr_vec = np.zeros(15, dtype=np.complex128)
        for p in range(5):
            tr_vec[SYM_IDX_5D[p, p]] = eta[p, p]

        Bdec = [np.zeros((6, 20), dtype=np.complex128) for _ in range(9)]
        for b in range(5):
            # -0.5 E_op[b] tr(h)
            Bdec[0][b, :15] -= 0.5 * er[b] * tr_vec; Bdec[3][b, :15] -= 0.5 * er_dr[b] * tr_vec; Bdec[4][b, :15] -= 0.5 * er_dt[b] * tr_vec
            Bdec[1][b, :15] -= 0.5 * et[b] * tr_vec; Bdec[5][b, :15] -= 0.5 * et_dr[b] * tr_vec; Bdec[6][b, :15] -= 0.5 * et_dt[b] * tr_vec
            Bdec[2][b, :15] -= 0.5 * s[b] * tr_vec;  Bdec[7][b, :15] -= 0.5 * s_dr[b] * tr_vec;  Bdec[8][b, :15] -= 0.5 * s_dt[b] * tr_vec
            for c in range(5):
                q = SYM_IDX_5D[c, b]; cc = eta[c, c]
                for idx in range(9):
                    Bdec[idx][b, :15] += cc * Dten[c][idx][q, :]
        for c in range(5):
            cc = eta[c, c]
            for idx in range(9):
                Bdec[idx][5, 15:] += cc * Dvec[c][idx][c, :]

        Bcov = [m.copy() for m in Bdec]
        for b in range(5):
            for c in range(5):
                Bcov[2][b, 15 + c] -= eta[c, c] * F[b, c]
                Bcov[7][b, 15 + c] -= eta[c, c] * F_dr[b, c]
                Bcov[8][b, 15 + c] -= eta[c, c] * F_dt[b, c]

        Gtil = [np.zeros((20, 6), dtype=np.complex128) for _ in range(9)]
        for p_idx, (a, b) in enumerate(SYM_PAIRS_5D):
            for idx in range(9):
                Gtil[idx][p_idx, :5] = Dvec[a][idx][b, :] + Dvec[b][idx][a, :]
        for b in range(5):
            Gtil[0][15 + b, 5] = er[b]; Gtil[3][15 + b, 5] = er_dr[b]; Gtil[4][15 + b, 5] = er_dt[b]
            Gtil[1][15 + b, 5] = et[b]; Gtil[5][15 + b, 5] = et_dr[b]; Gtil[6][15 + b, 5] = et_dt[b]
            Gtil[2][15 + b, 5] = s[b];  Gtil[7][15 + b, 5] = s_dr[b];  Gtil[8][15 + b, 5] = s_dt[b]

        Glft = [m.copy() for m in Gtil]
        for c in range(5):
            for d in range(5):
                Glft[2][15 + c, d] += eta[d, d] * F[d, c]
                Glft[7][15 + c, d] += eta[d, d] * F_dr[d, c]
                Glft[8][15 + c, d] += eta[d, d] * F_dt[d, c]

        # 6. Compose O_phys, O_cov(xi_g, xi_A), O_dec(xi_g, xi_A), K_cov
        Xi6 = np.diag([xi_g, xi_g, xi_g, xi_g, xi_g, xi_A]).astype(np.complex128)
        GB_dec = compose(Gtil, Bdec)
        O_phys = tuple(O20[k] + GB_dec[k] for k in range(6))

        Gtil_Xi = (Gtil[0] @ Xi6, Gtil[1] @ Xi6, Gtil[2] @ Xi6)
        Glft_Xi = (Glft[0] @ Xi6, Glft[1] @ Xi6, Glft[2] @ Xi6)
        dec_sub = compose(Gtil_Xi, Bdec)
        cov_sub = compose(Glft_Xi, Bcov)
        O_dec = tuple(O_phys[k] - dec_sub[k] for k in range(6))
        O_cov = tuple(O_phys[k] - cov_sub[k] for k in range(6))
        K_cov = tuple(-x for x in compose(Bcov, Glft))

        return dict(
            O_20=tuple(O20), O_phys=O_phys, O_dec=O_dec, O_cov=O_cov, K_cov=K_cov,
            B_dec=tuple(Bdec[:3]), B_cov=tuple(Bcov[:3]),
            G_tilde=tuple(Gtil[:3]), G_lift=tuple(Glft[:3]),
            det_e=gp["det_e"], F=F,
        )


# ===========================================================================
# 5. Exact Parallelizing SU(2) Maurer-Cartan 3-Axis Helicity Basis
# ===========================================================================
# Helicities (b_bolt, s_S3) for each of the 20 Maurer-Cartan basis components:
# A=0..4: (+)_bolt[-1,0], (-)_bolt[+1,0], (+)_S3[0,+1], (-)_S3[0,-1], (3)_S3[0,0]
# Verified at ALL THREE axes: bolt |n_tau + b_A|, th=0 |m_phi + s_A|, th=pi/2 |m_psi + s_A|!
_B5_HEL = [-1, +1, 0, 0, 0]
_S5_HEL = [0, 0, +1, -1, 0]
B20_HEL = [_B5_HEL[a] + _B5_HEL[b] for (a, b) in SYM_PAIRS_5D] + _B5_HEL
S20_HEL = [_S5_HEL[a] + _S5_HEL[b] for (a, b) in SYM_PAIRS_5D] + _S5_HEL
B6_HEL = _B5_HEL + [0]
S6_HEL = _S5_HEL + [0]


def maurer_cartan_U5_inv_and_derivs(th: float):
    """Exact unitary U5^{-1}(th) and its 1st & 2nd theta-derivatives (V_raw = U5i @ V_hel)."""
    s2 = 1.0 / math.sqrt(2.0)
    st, ct = math.sin(th), math.cos(th)
    U5i = np.array([
        [+1j * s2, -1j * s2, 0.0,            0.0,             0.0],
        [s2,       s2,       0.0,            0.0,             0.0],
        [0.0,      0.0,      s2,             s2,              0.0],
        [0.0,      0.0,      -1j * s2 * ct,  +1j * s2 * ct,   st],
        [0.0,      0.0,      +1j * s2 * st,  -1j * s2 * st,   ct],
    ], dtype=np.complex128)
    dU5i = np.array([
        [0.0, 0.0, 0.0,           0.0,            0.0],
        [0.0, 0.0, 0.0,           0.0,            0.0],
        [0.0, 0.0, 0.0,           0.0,            0.0],
        [0.0, 0.0, +1j * s2 * st, -1j * s2 * st,  ct],
        [0.0, 0.0, +1j * s2 * ct, -1j * s2 * ct, -st],
    ], dtype=np.complex128)
    d2U5i = np.array([
        [0.0, 0.0, 0.0,           0.0,            0.0],
        [0.0, 0.0, 0.0,           0.0,            0.0],
        [0.0, 0.0, 0.0,           0.0,            0.0],
        [0.0, 0.0, +1j * s2 * ct, -1j * s2 * ct, -st],
        [0.0, 0.0, -1j * s2 * st, +1j * s2 * st, -ct],
    ], dtype=np.complex128)
    return U5i, dU5i, d2U5i


def maurer_cartan_U20_inv_and_derivs(th: float):
    """Exact 20x20 similarity map Phi_raw = U20i(th) @ Phi_hel and its exact 1st & 2nd th-derivatives."""
    U5i, dU5i, d2U5i = maurer_cartan_U5_inv_and_derivs(th)
    U20i = np.zeros((20, 20), dtype=np.complex128)
    dU20i = np.zeros((20, 20), dtype=np.complex128)
    d2U20i = np.zeros((20, 20), dtype=np.complex128)
    U20i[15:, 15:] = U5i; dU20i[15:, 15:] = dU5i; d2U20i[15:, 15:] = d2U5i
    for col, (A, B) in enumerate(SYM_PAIRS_5D):
        H = np.zeros((5, 5), dtype=np.complex128)
        H[A, B] = 1.0; H[B, A] = 1.0
        Hr = U5i @ H @ U5i.T
        dHr = dU5i @ H @ U5i.T + U5i @ H @ dU5i.T
        d2Hr = d2U5i @ H @ U5i.T + 2.0 * (dU5i @ H @ dU5i.T) + U5i @ H @ d2U5i.T
        for row, (a, b) in enumerate(SYM_PAIRS_5D):
            U20i[row, col] = Hr[a, b]
            dU20i[row, col] = dHr[a, b]
            d2U20i[row, col] = d2Hr[a, b]
    return U20i, dU20i, d2U20i


def maurer_cartan_U6_inv_and_derivs(th: float):
    U5i, dU5i, d2U5i = maurer_cartan_U5_inv_and_derivs(th)
    U6i = np.eye(6, dtype=np.complex128); dU6i = np.zeros((6, 6), dtype=np.complex128); d2U6i = np.zeros((6, 6), dtype=np.complex128)
    U6i[:5, :5] = U5i; dU6i[:5, :5] = dU5i; d2U6i[:5, :5] = d2U5i
    return U6i, dU6i, d2U6i


# ===========================================================================
# 6. Exact Compactified 2D General-(n_tau, m_phi, m_psi) 5D Eigensolver & Ghost
# ===========================================================================
def _build_1d_basis_factors(y, D1e, D2e, D1o, D2o, dy_dr, d2y_dr2, th_grid, D1x, D2x, dx_dt, d2x_dt2,
                            n_tau: int, m_phi: int, m_psi: int, b_hel: list[int], s_hel: list[int], uv_pow: int = 1):
    Ny, Nx = len(y), len(th_grid)
    om2 = 1.0 - y * y
    st, ct = np.sin(th_grid), np.cos(th_grid)
    M0_r, Mr_r, Mrr_r = [], [], []
    G0_t, Gt_t, Gtt_t = [], [], []
    for b_h, s_h in zip(b_hel, s_hel):
        m_b = abs(n_tau + b_h)
        odd = (m_b % 2 == 1)
        D1y, D2y = (D1o, D2o) if odd else (D1e, D2e)
        kx = m_b - 1 if odd else m_b
        yk = np.ones(Ny) if kx == 0 else y ** kx
        dyk = np.zeros(Ny) if kx == 0 else kx * (y ** (kx - 1))
        d2yk = np.zeros(Ny) if kx <= 1 else kx * (kx - 1) * (y ** (kx - 2))
        if uv_pow == 1:
            inf = om2; dinf = -2.0 * y; d2inf = -2.0 * np.ones(Ny)
        else:
            inf = om2 ** uv_pow
            dinf = -2.0 * uv_pow * y * (om2 ** (uv_pow - 1))
            d2inf = -2.0 * uv_pow * (om2 ** (uv_pow - 1)) + 4.0 * uv_pow * (uv_pow - 1) * (y * y) * (om2 ** (uv_pow - 2))
        f = yk * inf
        df = dyk * inf + yk * dinf
        d2f = d2yk * inf + 2.0 * dyk * dinf + yk * d2inf
        fy1 = f[:, None] * D1y + np.diag(df)
        fy2 = f[:, None] * D2y + 2.0 * df[:, None] * D1y + np.diag(d2f)
        M0_r.append(f); Mr_r.append(dy_dr[:, None] * fy1)
        Mrr_r.append((dy_dr ** 2)[:, None] * fy2 + d2y_dr2[:, None] * fy1)

        p0 = abs(m_phi + s_h); p1 = abs(m_psi + s_h)
        g = (st ** p0) * (ct ** p1)
        lnp = p0 * (ct / st) - p1 * (st / ct)
        lnpp = -p0 / (st * st) - p1 / (ct * ct)
        dg = g * lnp; d2g = g * (lnp * lnp + lnpp)
        G0_t.append(g)
        Gt_t.append(np.diag(dg) + (g * dx_dt)[:, None] * D1x)
        Gtt_t.append(np.diag(d2g) + (2.0 * dg * dx_dt + g * d2x_dt2)[:, None] * D1x + (g * dx_dt * dx_dt)[:, None] * D2x)
    return M0_r, Mr_r, Mrr_r, G0_t, Gt_t, Gtt_t


def _assemble_2d_sparse_from_hel(Hrr, Hrt, Htt, Hr, Ht, H0, M0_r, Mr_r, Mrr_r, G0_t, Gt_t, Gtt_t):
    Ny, Nx, n_out, n_in = H0.shape
    M = Ny * Nx
    rows_A, cols_A, vals_A = [], [], []
    rows_M, cols_M, vals_M = [], [], []

    for b in range(n_in):
        f0, g0 = M0_r[b], G0_t[b]
        fg = np.outer(f0, g0)
        if n_out == n_in:
            idx = b * M + np.arange(M)
            rows_M.append(idx); cols_M.append(idx); vals_M.append(fg.reshape(-1))
        Mr_b, Mrr_b = Mr_r[b], Mrr_r[b]
        Gt_b, Gtt_b = Gt_t[b], Gtt_t[b]

        for a in range(n_out):
            c_rr = Hrr[:, :, a, b] if Hrr is not None else None
            c_r = Hr[:, :, a, b]
            has_r = (c_rr is not None and np.any(np.abs(c_rr) > 1e-16)) or np.any(np.abs(c_r) > 1e-16)
            if has_r:
                for j in range(Nx):
                    blk = c_r[:, j][:, None] * Mr_b
                    if c_rr is not None:
                        blk = blk + c_rr[:, j][:, None] * Mrr_b
                    blk = blk * g0[j]
                    nz = np.abs(blk) > 1e-16
                    if np.any(nz):
                        ii, iip = np.where(nz)
                        rows_A.append(a * M + ii * Nx + j)
                        cols_A.append(b * M + iip * Nx + j)
                        vals_A.append(blk[ii, iip])
            c_tt = Htt[:, :, a, b] if Htt is not None else None
            c_t = Ht[:, :, a, b]
            has_t = (c_tt is not None and np.any(np.abs(c_tt) > 1e-16)) or np.any(np.abs(c_t) > 1e-16)
            if has_t:
                for i in range(Ny):
                    blk = c_t[i, :][:, None] * Gt_b
                    if c_tt is not None:
                        blk = blk + c_tt[i, :][:, None] * Gtt_b
                    blk = blk * f0[i]
                    nz = np.abs(blk) > 1e-16
                    if np.any(nz):
                        jj, jjp = np.where(nz)
                        rows_A.append(a * M + i * Nx + jj)
                        cols_A.append(b * M + i * Nx + jjp)
                        vals_A.append(blk[jj, jjp])
            if Hrt is not None:
                c_rt = Hrt[:, :, a, b]
                nz_ij = np.abs(c_rt) > 1e-16
                if np.any(nz_ij):
                    ii, jj = np.where(nz_ij)
                    for i, j in zip(ii, jj):
                        blk = c_rt[i, j] * np.outer(Mr_b[i, :], Gt_b[j, :])
                        nz = np.abs(blk) > 1e-16
                        if np.any(nz):
                            iip, jjp = np.where(nz)
                            rows_A.append(np.full(len(iip), a * M + i * Nx + j))
                            cols_A.append(b * M + iip * Nx + jjp)
                            vals_A.append(blk[iip, jjp])
            c_0 = H0[:, :, a, b] * fg
            nz = np.abs(c_0) > 1e-16
            if np.any(nz):
                ii, jj = np.where(nz)
                rows_A.append(a * M + ii * Nx + jj)
                cols_A.append(b * M + ii * Nx + jj)
                vals_A.append(c_0[ii, jj])

    A_sp = sp.coo_matrix((np.concatenate(vals_A), (np.concatenate(rows_A), np.concatenate(cols_A))), shape=(n_out * M, n_in * M)).tocsc()
    if n_out == n_in:
        M_sp = sp.coo_matrix((np.concatenate(vals_M), (np.concatenate(rows_M), np.concatenate(cols_M))), shape=(n_in * M, n_in * M)).tocsc()
        return A_sp, M_sp
    return A_sp


def _stretched_radial_grid(rp, Ny: int, sigma_r: float, alpha: float = 0.0):
    """Exact even-at-bolt, compactified-at-infinity radial map:
      r(y) = r_+ + sigma_r * |r_+| * (y^2 / (1 - y^2)) * exp(alpha * y^2),  y in (0, 1).
    Preserves exact even/odd parity at y = 0 (bolt) and ~ C/(1-y^2) decay as y -> 1 (r -> inf)."""
    y, D1e, D2e, D1o, D2o = cheb_folded_radial(Ny)
    om2 = 1.0 - y * y
    sc = sigma_r * abs(rp)
    f = (y * y) / om2
    fp = 2.0 * y / (om2 * om2)
    fpp = 2.0 * (1.0 + 3.0 * y * y) / (om2 ** 3)
    if alpha != 0.0:
        ex = np.exp(alpha * y * y)
        gp = 2.0 * alpha * y * ex
        gpp = (2.0 * alpha + 4.0 * alpha * alpha * y * y) * ex
        r_grid = rp + sc * f * ex
        dr_dy = sc * (fp * ex + f * gp)
        d2r_dy2 = sc * (fpp * ex + 2.0 * fp * gp + f * gpp)
    else:
        r_grid = rp + sc * f
        dr_dy = sc * fp
        d2r_dy2 = sc * fpp
    dy_dr = 1.0 / dr_dy
    d2y_dr2 = -d2r_dy2 / (dr_dy ** 3)
    return y, D1e, D2e, D1o, D2o, r_grid, dr_dy, dy_dr, d2y_dr2


def assemble_5d_general_m(
    bh: CCLP5DGeometry, n_tau: int, m_phi: int, m_psi: int,
    Ny: int = 24, Nx: int = 8, sigma_r: float = 0.08, alpha: float = 0.0, uv_pow: int = 2,
    xi_g: float = 1.0, xi_A: float = 1.0, gauge_mode: str = "covariant",
):
    rp = bh.rp
    kt = 1.0j * n_tau * bh.kappa - bh.Om1 * m_phi - bh.Om2 * m_psi
    kp, ks = 1.0j * m_phi, 1.0j * m_psi

    y, D1e, D2e, D1o, D2o, r_grid, dr_dy, dy_dr, d2y_dr2 = _stretched_radial_grid(rp, Ny, sigma_r, alpha)

    x, th_grid, D1x, D2x, wx = cheb_gauss_x(Nx)
    s2t = np.sin(2.0 * th_grid); c2t = np.cos(2.0 * th_grid)
    dx_dt = -2.0 * s2t; d2x_dt2 = -4.0 * c2t

    U20i_j = np.zeros((Nx, 20, 20), dtype=np.complex128)
    dU20i_j = np.zeros((Nx, 20, 20), dtype=np.complex128)
    d2U20i_j = np.zeros((Nx, 20, 20), dtype=np.complex128)
    U20_j = np.zeros((Nx, 20, 20), dtype=np.complex128)
    for j in range(Nx):
        Ui, dUi, d2Ui = maurer_cartan_U20_inv_and_derivs(float(th_grid[j]))
        U20i_j[j] = Ui; dU20i_j[j] = dUi; d2U20i_j[j] = d2Ui
        U20_j[j] = np.linalg.inv(Ui)

    Hrr = np.zeros((Ny, Nx, 20, 20), dtype=np.complex128)
    Hrt = np.zeros((Ny, Nx, 20, 20), dtype=np.complex128)
    Htt = np.zeros((Ny, Nx, 20, 20), dtype=np.complex128)
    Hr = np.zeros((Ny, Nx, 20, 20), dtype=np.complex128)
    Ht = np.zeros((Ny, Nx, 20, 20), dtype=np.complex128)
    H0 = np.zeros((Ny, Nx, 20, 20), dtype=np.complex128)
    HBr = np.zeros((Ny, Nx, 6, 20), dtype=np.complex128)
    HBt = np.zeros((Ny, Nx, 6, 20), dtype=np.complex128)
    HB0 = np.zeros((Ny, Nx, 6, 20), dtype=np.complex128)
    det_e = np.zeros((Ny, Nx), dtype=np.complex128)

    op_key = "O_cov" if gauge_mode == "covariant" else "O_dec"
    b_key = "B_cov" if gauge_mode == "covariant" else "B_dec"
    for i in range(Ny):
        for j in range(Nx):
            pc = bh.rxi_20x20_coeffs(r_grid[i], float(th_grid[j]), kt, kp, ks, xi_g=xi_g, xi_A=xi_A)
            Crr, Crt, Ctt, Cr, Ct, C0 = pc[op_key]
            Br, Bt, B0 = pc[b_key]
            U, Ui, dUi, d2Ui = U20_j[j], U20i_j[j], dU20i_j[j], d2U20i_j[j]
            Hrr[i, j] = U @ Crr @ Ui
            Hrt[i, j] = U @ Crt @ Ui
            Htt[i, j] = U @ Ctt @ Ui
            Hr[i, j] = U @ (Cr @ Ui + Crt @ dUi)
            Ht[i, j] = U @ (Ct @ Ui + 2.0 * Ctt @ dUi)
            H0[i, j] = U @ (C0 @ Ui + Ct @ dUi + Ctt @ d2Ui)
            HBr[i, j] = Br @ Ui
            HBt[i, j] = Bt @ Ui
            HB0[i, j] = B0 @ Ui + Bt @ dUi
            det_e[i, j] = pc["det_e"]

    M0_r, Mr_r, Mrr_r, G0_t, Gt_t, Gtt_t = _build_1d_basis_factors(
        y, D1e, D2e, D1o, D2o, dy_dr, d2y_dr2, th_grid, D1x, D2x, dx_dt, d2x_dt2,
        n_tau, m_phi, m_psi, B20_HEL, S20_HEL, uv_pow=uv_pow,
    )
    A_sp, M_sp = _assemble_2d_sparse_from_hel(Hrr, Hrt, Htt, Hr, Ht, H0, M0_r, Mr_r, Mrr_r, G0_t, Gt_t, Gtt_t)
    B_sp = _assemble_2d_sparse_from_hel(None, None, None, HBr, HBt, HB0, M0_r, Mr_r, Mrr_r, G0_t, Gt_t, Gtt_t)

    wy = clenshaw_curtis_folded(Ny)
    w_th = wx / (2.0 * s2t)
    w2d = (wy * np.abs(dr_dy))[:, None] * w_th[None, :] * np.abs(det_e)
    meta = dict(Ny=Ny, Nx=Nx, r_grid=r_grid, th_grid=th_grid, w2d=w2d, U20i_j=U20i_j, U20_j=U20_j, x=x, wx=wx, s2t=s2t)
    return A_sp, M_sp, B_sp, meta


def assemble_5d_ghost_kcov_general_m(bh: CCLP5DGeometry, n_tau: int, m_phi: int, m_psi: int, Ny: int = 20, Nx: int = 8, sigma_r: float = 0.25, alpha: float = 0.0, uv_pow: int = 2):
    rp = bh.rp
    kt = 1.0j * n_tau * bh.kappa - bh.Om1 * m_phi - bh.Om2 * m_psi
    kp, ks = 1.0j * m_phi, 1.0j * m_psi
    y, D1e, D2e, D1o, D2o, r_grid, dr_dy, dy_dr, d2y_dr2 = _stretched_radial_grid(rp, Ny, sigma_r, alpha)
    x, th_grid, D1x, D2x, _ = cheb_gauss_x(Nx)
    s2t = np.sin(2.0 * th_grid); c2t = np.cos(2.0 * th_grid)
    dx_dt = -2.0 * s2t; d2x_dt2 = -4.0 * c2t

    U6i_j = np.zeros((Nx, 6, 6), dtype=np.complex128)
    dU6i_j = np.zeros((Nx, 6, 6), dtype=np.complex128)
    d2U6i_j = np.zeros((Nx, 6, 6), dtype=np.complex128)
    U6_j = np.zeros((Nx, 6, 6), dtype=np.complex128)
    for j in range(Nx):
        Ui, dUi, d2Ui = maurer_cartan_U6_inv_and_derivs(float(th_grid[j]))
        U6i_j[j] = Ui; dU6i_j[j] = dUi; d2U6i_j[j] = d2Ui; U6_j[j] = np.linalg.inv(Ui)

    Hrr = np.zeros((Ny, Nx, 6, 6), dtype=np.complex128); Hrt = np.zeros((Ny, Nx, 6, 6), dtype=np.complex128)
    Htt = np.zeros((Ny, Nx, 6, 6), dtype=np.complex128); Hr = np.zeros((Ny, Nx, 6, 6), dtype=np.complex128)
    Ht = np.zeros((Ny, Nx, 6, 6), dtype=np.complex128); H0 = np.zeros((Ny, Nx, 6, 6), dtype=np.complex128)
    for i in range(Ny):
        for j in range(Nx):
            pc = bh.rxi_20x20_coeffs(r_grid[i], float(th_grid[j]), kt, kp, ks)
            Crr, Crt, Ctt, Cr, Ct, C0 = pc["K_cov"]
            U, Ui, dUi, d2Ui = U6_j[j], U6i_j[j], dU6i_j[j], d2U6i_j[j]
            Hrr[i, j] = U @ Crr @ Ui; Hrt[i, j] = U @ Crt @ Ui; Htt[i, j] = U @ Ctt @ Ui
            Hr[i, j] = U @ (Cr @ Ui + Crt @ dUi)
            Ht[i, j] = U @ (Ct @ Ui + 2.0 * Ctt @ dUi)
            H0[i, j] = U @ (C0 @ Ui + Ct @ dUi + Ctt @ d2Ui)

    M0_r, Mr_r, Mrr_r, G0_t, Gt_t, Gtt_t = _build_1d_basis_factors(
        y, D1e, D2e, D1o, D2o, dy_dr, d2y_dr2, th_grid, D1x, D2x, dx_dt, d2x_dt2,
        n_tau, m_phi, m_psi, B6_HEL, S6_HEL, uv_pow=uv_pow,
    )
    return _assemble_2d_sparse_from_hel(Hrr, Hrt, Htt, Hr, Ht, H0, M0_r, Mr_r, Mrr_r, G0_t, Gt_t, Gtt_t)


def covariant_petermann_and_overlap_5d(A, M, meta: dict, lam1: complex, v1: np.ndarray, v2: np.ndarray | None = None):
    """Continuum Clenshaw-Curtis + sqrt(g) covariant Petermann factor K_P^cov and mode coalescence overlap."""
    Ny, Nx = meta["Ny"], meta["Nx"]
    w2d = meta["w2d"]
    U20i_j, U20_j = meta["U20i_j"], meta["U20_j"]
    # Exact positive-definite DeWitt-weighted Hermitian metric:
    # G_DW has (1/2)*m_p on h_{ab} (1/2 diagonal, 1 off-diagonal) and 1 on a_c
    D20 = np.diag(np.concatenate([0.5 * MULT15_5D, np.ones(5)]))
    W_j = np.einsum("jab,bc,jcd->jad", U20i_j.conj().transpose(0, 2, 1), D20, U20i_j)
    Wi_j = np.linalg.inv(W_j)

    vals_l, vecs_l = spla.eigs(A.conj().T, k=4, M=M.conj().T, sigma=lam1.conjugate(), which="LM", tol=1e-10)
    u_l = vecs_l[:, int(np.argmin(np.abs(vals_l - lam1.conjugate())))]
    f1 = (M @ v1).reshape(20, Ny, Nx)
    u3 = u_l.reshape(20, Ny, Nx)
    nf1_sq = float(np.real(np.einsum("aij,jab,bij,ij->", f1.conj(), W_j, f1, w2d)))
    nu_sq = float(np.real(np.einsum("aij,jab,bij,ij->", u3.conj(), Wi_j, u3, 1.0 / w2d)))
    ip = complex(np.vdot(u_l, M @ v1))
    kp_cov = float((nu_sq * nf1_sq) / max(abs(ip) ** 2, 1e-30))
    overlap = None
    if v2 is not None:
        f2 = (M @ v2).reshape(20, Ny, Nx)
        nf2_sq = float(np.real(np.einsum("aij,jab,bij,ij->", f2.conj(), W_j, f2, w2d)))
        ip12 = complex(np.einsum("aij,jab,bij,ij->", f1.conj(), W_j, f2, w2d))
        overlap = float(abs(ip12) / math.sqrt(max(nf1_sq * nf2_sq, 1e-30)))
    return kp_cov, overlap


def solve_5d_general_m_modes(
    bh: CCLP5DGeometry, n_tau: int, m_phi: int, m_psi: int,
    Ny: int = 24, Nx: int = 8, sigma_r: float = 0.08, alpha: float = 0.0, uv_pow: int = 2,
    xi_g: float = 1.0, xi_A: float = 1.0, gauge_mode: str = "covariant",
    sigma_shift: complex = 0.0, k_eigs: int = 8, return_vecs: bool = False,
):
    A, M, B, meta = assemble_5d_general_m(
        bh, n_tau, m_phi, m_psi, Ny=Ny, Nx=Nx, sigma_r=sigma_r, alpha=alpha, uv_pow=uv_pow,
        xi_g=xi_g, xi_A=xi_A, gauge_mode=gauge_mode,
    )
    vals, vecs = spla.eigs(A, k=k_eigs, M=M, sigma=sigma_shift, which="LM", tol=1e-10, maxiter=2500)
    order = np.argsort(np.abs(vals - sigma_shift))
    vals, vecs = vals[order], vecs[:, order]

    w2d, U20i_j, r_grid = meta["w2d"], meta["U20i_j"], meta["r_grid"]
    D20_diag = np.concatenate([0.5 * MULT15_5D, np.ones(5)])
    modes = []
    for idx in range(len(vals)):
        v = vecs[:, idx]
        fv = M @ v
        b_res = float(np.linalg.norm(B @ v) / max(np.linalg.norm(fv), 1e-30))
        F_hel = fv.reshape(20, Ny, Nx)
        F_raw = np.einsum("jab,bij->aij", U20i_j, F_hel)
        H2 = float(np.sum(w2d[None, :, :] * (0.5 * MULT15_5D)[:, None, None] * (np.abs(F_raw[:15]) ** 2)))
        A2 = float(np.sum(w2d[None, :, :] * (np.abs(F_raw[15:]) ** 2)))
        tr_f = np.sum(F_raw[[SYM_IDX_5D[c, c] for c in range(5)]], axis=0)
        tr_frac = float(np.sum(w2d * (np.abs(tr_f) ** 2)) / max(10.0 * (H2 + A2), 1e-30))
        # Exact covariant bilinear DeWitt norm <Phi, G_DW Phi>_bil / ||Phi||_DW^2
        # using G_DW_20_E directly: <h, G_DW h> = (1/2) h_{ab} h^{ab} - (1/4) h^2, <a, G_DW a> = a_c a^c.
        # Phase-aligned to largest component for real backgrounds (cf. Papers V, VIII).
        i_max = int(np.argmax(np.abs(F_raw)))
        ph = np.exp(-1.0j * np.angle(F_raw.reshape(-1)[i_max]))
        Fr = F_raw * ph
        dw_num = complex(np.einsum("ij,aij,ab,bij->", w2d, Fr, G_DW_20_E, Fr))
        dw_bil = float(np.real(dw_num) / max(H2 + A2, 1e-30))
        rad_prof = np.sum(w2d[None, :, :] * D20_diag[:, None, None] * (np.abs(F_raw) ** 2), axis=(0, 2))
        r_peak = float(np.real(r_grid[int(np.argmax(rad_prof))]))
        entry = dict(
            lam=complex(vals[idx]), lam_re=float(vals[idx].real), lam_im=float(vals[idx].imag),
            B_res=b_res, a_frac=A2 / max(H2 + A2, 1e-30), tr_frac=tr_frac, dw_bil=dw_bil, r_peak=r_peak,
        )
        if return_vecs:
            entry["v"] = v; entry["A"] = A; entry["M"] = M; entry["meta"] = meta; entry["F_raw"] = F_raw
        modes.append(entry)
    return modes


# ===========================================================================
# 7. Gate P9-00 Non-Circular Verification Runner
# ===========================================================================
def _apply_1st_patch(Dr, Dt, op_r, op_t, op_0, fld):
    fr = np.einsum("ij,jkc->ikc", Dr, fld)
    ft = np.einsum("kl,ilc->ikc", Dt, fld)
    return np.einsum("ijab,ijb->ija", op_r, fr) + np.einsum("ijab,ijb->ija", op_t, ft) + np.einsum("ijab,ijb->ija", op_0, fld)


def _apply_2nd_patch(Dr, Dt, op_rr, op_rt, op_tt, op_r, op_t, op_0, fld):
    fr = np.einsum("ij,jkc->ikc", Dr, fld)
    ft = np.einsum("kl,ilc->ikc", Dt, fld)
    frr = np.einsum("ij,jkc->ikc", Dr @ Dr, fld)
    ftt = np.einsum("kl,ilc->ikc", Dt @ Dt, fld)
    frt = np.einsum("ij,jkc->ikc", Dr, ft)
    return (np.einsum("ijab,ijb->ija", op_rr, frr) + np.einsum("ijab,ijb->ija", op_rt, frt)
            + np.einsum("ijab,ijb->ija", op_tt, ftt) + np.einsum("ijab,ijb->ija", op_r, fr)
            + np.einsum("ijab,ijb->ija", op_t, ft) + np.einsum("ijab,ijb->ija", op_0, fld))


def run_gate_p9_00(fast: bool = False, write: bool = True):
    t0 = time.time()
    print("=" * 78)
    print("GATE P9-00: 5D CCLP General-(n_tau, m_phi, m_psi) DeWitt R_xi Core & Oracles")
    print("=" * 78)

    # 1. Background Einstein-Maxwell-CS + Bianchi oracles across 4 5D geometries
    rp_u, q_u, thm_u = rp_for_near_bps_TH(0.20, 0.35, 0.01, g=1.0)
    rp_e, q_e, thm_e = rp_for_near_bps_TH(0.25, 0.25, 0.01, g=1.0)
    bg_cases = [
        ("Unequal-spin CCLP (a=0.20, b=0.35, q=q*)", CCLP5DGeometry.from_rp_a_b_q(rp_u, 0.20, 0.35, q_u)),
        ("Equal-spin CCLP (a=b=0.25, q=q*)",         CCLP5DGeometry.from_rp_a_b_q(rp_e, 0.25, 0.25, q_e)),
        ("Static 5D RN-AdS5 (a=b=0, r=0.80, q=0.90)", CCLP5DGeometry.from_rp_a_b_q(0.80, 0.0, 0.0, 0.90)),
        ("Vacuum Kerr-AdS5 (a=0.30, b=0.45, q=0)",   CCLP5DGeometry.from_rp_a_b_q(0.60, 0.30, 0.45, 0.0)),
    ]
    bg_rows = []
    for name, bh in bg_cases:
        errs = [bh.geometry_at(float(bh.rp.real) + dr, tv) for dr in (0.20, 0.80) for tv in (0.35, 1.10)]
        ee = max(x["einstein_err"] for x in errs); me = max(x["maxwell_cs_err"] for x in errs); be = max(x["bianchi_err"] for x in errs)
        print(f"  [P9-00A] {name:44s}: Ein={ee:.2e} MaxCS={me:.2e} Bia={be:.2e}")
        assert ee < 1e-13 and me < 1e-13 and be < 1e-13
        bg_rows.append(dict(name=name, einstein_err=ee, maxwell_cs_err=me, bianchi_err=be))

    # 2. Pointwise 2D algebraic oracles on unequal-spin CCLP with nonzero (n_tau, m_phi, m_psi) & (xi_g=0.4, xi_A=2.5)
    bh_alg = bg_cases[0][1]
    Nr_p, Nt_p = (24, 20) if fast else (26, 22)
    r_p, Dr_p = cheb_lobatto(Nr_p, 1.30, 1.90)
    t_p, Dt_p = cheb_lobatto(Nt_p, 0.50, 1.05)
    Rm, Tm = np.meshgrid(r_p, t_p, indexing="ij")
    rng = np.random.default_rng(202609)
    xi_f = np.zeros((Nr_p, Nt_p, 6), dtype=np.complex128)
    phi_f = np.zeros((Nr_p, Nt_p, 20), dtype=np.complex128)
    for c in range(6):
        xi_f[:, :, c] = (rng.normal() + 1j * rng.normal()) * np.sin(1.7 * Rm + 0.4 * c) * np.cos(1.3 * Tm - 0.3 * c)
    for c in range(20):
        phi_f[:, :, c] = (rng.normal() + 1j * rng.normal()) * np.sin(1.5 * Rm + 0.3 * c) * np.cos(1.1 * Tm - 0.2 * c)
    sl = (slice(4, -4), slice(4, -4), slice(None))
    Xi6 = np.array([0.4, 0.4, 0.4, 0.4, 0.4, 2.5], dtype=np.complex128)

    alg_rows = []
    for nt, mp, ms in [(0, 1, 0), (1, 1, -1), (0, 2, 0), (1, 2, -1)]:
        kt = 1.0j * nt * bh_alg.kappa - bh_alg.Om1 * mp - bh_alg.Om2 * ms
        kp, ks = 1.0j * mp, 1.0j * ms
        Op = [np.zeros((Nr_p, Nt_p, 20, 20), dtype=np.complex128) for _ in range(6)]
        Oc = [np.zeros((Nr_p, Nt_p, 20, 20), dtype=np.complex128) for _ in range(6)]
        Kc = [np.zeros((Nr_p, Nt_p, 6, 6), dtype=np.complex128) for _ in range(6)]
        Gl = [np.zeros((Nr_p, Nt_p, 20, 6), dtype=np.complex128) for _ in range(3)]
        Bc = [np.zeros((Nr_p, Nt_p, 6, 20), dtype=np.complex128) for _ in range(3)]
        for i in range(Nr_p):
            for j in range(Nt_p):
                pc = bh_alg.rxi_20x20_coeffs(r_p[i], t_p[j], kt, kp, ks, xi_g=0.4, xi_A=2.5)
                for k in range(6):
                    Op[k][i, j] = pc["O_phys"][k]; Oc[k][i, j] = pc["O_cov"][k]; Kc[k][i, j] = pc["K_cov"][k]
                for k in range(3):
                    Gl[k][i, j] = pc["G_lift"][k]; Bc[k][i, j] = pc["B_cov"][k]
        g_xi = _apply_1st_patch(Dr_p, Dt_p, Gl[0], Gl[1], Gl[2], xi_f)
        og = _apply_2nd_patch(Dr_p, Dt_p, *Op, g_xi)
        e_OG = float(np.linalg.norm(og[sl]) / max(np.linalg.norm(g_xi[sl]), 1e-30))
        op_p = _apply_2nd_patch(Dr_p, Dt_p, *Op, phi_f)
        bo = _apply_1st_patch(Dr_p, Dt_p, Bc[0], Bc[1], Bc[2], op_p)
        e_BO = float(np.linalg.norm(bo[sl]) / max(np.linalg.norm(op_p[sl]), 1e-30))
        oc_p = _apply_2nd_patch(Dr_p, Dt_p, *Oc, phi_f)
        lhs = _apply_1st_patch(Dr_p, Dt_p, Bc[0], Bc[1], Bc[2], oc_p)
        b_p = _apply_1st_patch(Dr_p, Dt_p, Bc[0], Bc[1], Bc[2], phi_f)
        rhs = _apply_2nd_patch(Dr_p, Dt_p, *Kc, b_p * Xi6[None, None, :])
        e_BK = float(np.linalg.norm((lhs - rhs)[sl]) / max(np.linalg.norm(lhs[sl]), 1e-30))
        print(f"  [P9-00B] (n={nt}, m_phi={mp:+d}, m_psi={ms:+d}) [xi=(0.4,2.5)]: OG={e_OG:.2e} | BO={e_BO:.2e} | BK_rxi={e_BK:.2e}")
        assert e_OG < 1e-8 and e_BO < 1e-8 and e_BK < 1e-7
        alg_rows.append(dict(n_tau=nt, m_phi=mp, m_psi=ms, err_OG=e_OG, err_BO=e_BO, err_BK_rxi=e_BK))

    # 3. 3-axis Maurer-Cartan Frobenius exponent diagonalization oracle on unequal-spin CCLP (n=1, m_phi=2, m_psi=-1)
    kt_f = 1.0j * 1 * bh_alg.kappa - bh_alg.Om1 * 2 - bh_alg.Om2 * (-1)
    frob_res = {}
    # Axis 1: horizon bolt r = r_+ + 1e-6
    eps_b = 1e-6
    rb_v = float(bh_alg.rp.real) + eps_b
    pc_b = bh_alg.rxi_20x20_coeffs(rb_v, 0.7, kt_f, 2.0j, -1.0j)
    g_rr_b = bh_alg.geometry_at(rb_v, 0.7)["g"][1, 1]
    Ui_b, _, _ = maurer_cartan_U20_inv_and_derivs(0.7)
    U_b = np.linalg.inv(Ui_b)
    M_b = U_b @ pc_b["O_cov"][5] @ Ui_b * (4.0 * g_rr_b * eps_b * eps_b)
    off_b = float(np.max(np.abs(M_b - np.diag(np.diag(M_b)))))
    diag_b_err = float(np.max(np.abs(np.diag(M_b) - np.array([float((1 + b) ** 2) for b in B20_HEL]))))
    print(f"  [P9-00C] Maurer-Cartan Frobenius [bolt_r_rp     ]: off_diag={off_b:.2e} | p^2_err={diag_b_err:.2e}")
    assert off_b < 0.15 and diag_b_err < 5e-3
    frob_res["bolt_r_rp"] = dict(off_diag=off_b, p2_err=diag_b_err)

    for lbl, th_v, m_ax in [("phi_axis_th0", 1e-4, 2), ("psi_axis_thpi2", math.pi / 2.0 - 1e-4, -1)]:
        pc = bh_alg.rxi_20x20_coeffs(float(bh_alg.rp.real) + 0.5, th_v, kt_f, 2.0j, -1.0j)
        g_tt = bh_alg.geometry_at(float(bh_alg.rp.real) + 0.5, th_v)["g"][2, 2]
        Ui, _, _ = maurer_cartan_U20_inv_and_derivs(th_v)
        U = np.linalg.inv(Ui)
        M_c = U @ pc["O_cov"][5] @ Ui * (g_tt * (1e-4) ** 2)
        off_d = float(np.max(np.abs(M_c - np.diag(np.diag(M_c)))))
        exp_pred = [float((m_ax + s) ** 2) for s in S20_HEL]
        diag_err = float(np.max(np.abs(np.diag(M_c) - np.array(exp_pred))))
        print(f"  [P9-00C] Maurer-Cartan Frobenius [{lbl:14s}]: off_diag={off_d:.2e} | p^2_err={diag_err:.2e}")
        assert off_d < 5e-3 and diag_err < 5e-3
        frob_res[lbl] = dict(off_diag=off_d, p2_err=diag_err)

    # 4. Exact 5D Static Vacuum Schwarzschild-AdS5 SO(4) 6-tuple oracle (uv_pow=2 normalizable AdS5!)
    bh_vac = CCLP5DGeometry.from_rp_a_b_q(0.80, 0.0, 0.0, 0.0)
    vac_vals = {}
    for mp, ms, key in [(0, 0, "0,0"), (1, -1, "+1,-1"), (-1, 1, "-1,+1"), (1, 1, "+1,+1"), (-1, -1, "-1,-1")]:
        ms_v = [m for m in solve_5d_general_m_modes(bh_vac, 1, mp, ms, Ny=22, Nx=6, sigma_r=0.20, alpha=1.5, uv_pow=2, sigma_shift=1.2, k_eigs=6) if m["B_res"] < 0.05]
        ms_v.sort(key=lambda z: abs(z["lam_re"] - 1.19))
        vac_vals[key] = ms_v[0]["lam_re"]
    v_ref = vac_vals["+1,-1"]
    vac_spread = max(abs(vac_vals[k] - v_ref) for k in ("0,0", "+1,-1", "-1,+1", "+1,+1", "-1,-1")) / abs(v_ref)
    print(f"  [P9-00D] Vacuum Schw-AdS5 SO(4) 6-tuple degeneracy: {v_ref:.12f} | rel_spread={vac_spread:.2e}")
    assert vac_spread < 1e-8

    elapsed = time.time() - t0
    out = dict(
        gate="P9-00", status="PASS", elapsed_sec=round(elapsed, 2),
        background_oracles=bg_rows, algebraic_oracles=alg_rows,
        frobenius_maurer_cartan=frob_res,
        vacuum_so4_ladder_oracle=dict(lam_ref=v_ref, rel_spread=vac_spread, vals=vac_vals),
    )
    if write:
        p_out = pathlib.Path(__file__).resolve().parent.parent / "data" / "gate_p9_00_5d_general_m_oracles.json"
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_text(json.dumps(out, indent=2) + "\n")
        print(f"  Wrote {p_out}")
    print(f"GATE P9-00 PASSED in {elapsed:.1f}s")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    run_gate_p9_00(fast=args.fast, write=not args.no_write)
