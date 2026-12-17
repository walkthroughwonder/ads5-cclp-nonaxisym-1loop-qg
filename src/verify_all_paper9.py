#!/usr/bin/env python3
"""
Paper IX — Master Verification & Raw-Array Recompute Harness (`verify_all_paper9.py`):
======================================================================================
Audits all five Paper IX computational gates (P9-00..P9-04), recomputes key spreads
and bounds directly from archived raw JSON arrays (zero trust in summary fields alone),
and verifies SHA-256 manifest integrity.

Modes:
  --archive-only : Recompute & verify all archived JSON assertions + SHA-256 manifest (< 1s).
  --verify-fast  : Run live fast execution of P9-00..P9-04 (--no-write) + archived assertions + SHA-256.
  --full         : Run full production recomputation of P9-00..P9-04 + P9-05 figure + archived assertions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import subprocess
import sys
import time
import numpy as np

REPO_DIR = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = REPO_DIR / "src"
DATA_DIR = REPO_DIR / "data"


def verify_sha256_manifest():
    man = REPO_DIR / "MANIFEST_SHA256.txt"
    if not man.exists():
        print("  [MANIFEST] MANIFEST_SHA256.txt not yet sealed (skipping until release seal).")
        return 0
    lines = [ln.strip() for ln in man.read_text().splitlines() if ln.strip()]
    for ln in lines:
        expected, rel = ln.split(None, 1)
        p = REPO_DIR / rel
        assert p.exists(), f"Missing manifest file: {rel}"
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual == expected, f"SHA-256 mismatch for {rel}: {actual} != {expected}"
    print(f"  [MANIFEST] {len(lines)}/{len(lines)} SHA-256 checksums OK!")
    return len(lines)


def verify_archived_datasets():
    d0 = json.loads((DATA_DIR / "gate_p9_00_5d_general_m_oracles.json").read_text())
    d1 = json.loads((DATA_DIR / "gate_p9_01_cs_chiral_splitting_and_ptep.json").read_text())
    d2 = json.loads((DATA_DIR / "gate_p9_02_black_resonator_and_nt0_audit.json").read_text())
    d3 = json.loads((DATA_DIR / "gate_p9_03_5d_nonaxisym_gravitino_tower.json").read_text())
    d4 = json.loads((DATA_DIR / "gate_p9_04_analytic_cs_thermo_and_ledger.json").read_text())

    # 1. Gate P9-00 raw-array recomputations
    for row in d0["background_oracles"]:
        assert row["einstein_err"] < 1e-13 and row["maxwell_cs_err"] < 1e-13 and row["bianchi_err"] < 1e-13
    for row in d0["algebraic_oracles"]:
        assert row["err_OG"] < 1e-9 and row["err_BO"] < 1e-10 and row["err_BK_rxi"] < 1e-9
    v_vals = list(d0["vacuum_so4_ladder_oracle"]["vals"].values())
    v_ref = d0["vacuum_so4_ladder_oracle"]["lam_ref"]
    recomp_so4 = max(abs(x - v_ref) for x in v_vals) / abs(v_ref)
    assert recomp_so4 < 1e-10 and abs(recomp_so4 - d0["vacuum_so4_ladder_oracle"]["rel_spread"]) < 1e-15

    # 2. Gate P9-01 raw-array recomputations
    for lbl, oc in d1["oracles_1d"].items():
        assert oc["einstein_err"] < 1e-13 and oc["err_OG"] < 1e-10 and oc["err_BO"] < 5e-10 and oc["err_BK"] < 5e-10
    p1 = d1["parity_1d_vs_2d"]
    assert p1["su2_R"]["rel_diff_1d2d"] < 1e-9 and p1["su2_L"]["rel_diff_1d2d"] < 1e-8
    assert p1["su2_R"]["triplet_spread"] < 1e-9 and p1["su2_L"]["triplet_spread"] < 1e-9
    # Recompute 5-corner R_xi spread directly from raw corner array!
    c_p1 = d1["chiral_cs_ptep"]["rxi_5corner_T1e3"]["corners"]
    assert len(c_p1) == 5
    ref_p1 = complex(c_p1[0]["lam_re"], c_p1[0]["lam_im"])
    recomp_rxi_p1 = max(abs(complex(r["lam_re"], r["lam_im"]) - ref_p1) for r in c_p1) / abs(ref_p1)
    assert recomp_rxi_p1 < 2e-4 and abs(recomp_rxi_p1 - d1["chiral_cs_ptep"]["rxi_5corner_T1e3"]["rel_spread"]) < 1e-12
    assert d1["chiral_cs_ptep"]["R2_sqrt_fit"] > 0.9999
    assert d1["chiral_cs_ptep"]["peak_K_P_cov"] > 500.0 and d1["chiral_cs_ptep"]["peak_overlap_cov"] > 0.99
    assert 0.99 < d1["chiral_cs_ptep"]["K_P_cov_hermitian_q0_cal"] < 1.02
    assert d1["chiral_cs_ptep"]["T_EP_grid_rel_shift"] < 2e-4
    # Recompute exact Krein equipartition a_frac^DW = 1/2 from raw broken-PT scan rows!
    cpx_rows = [r for r in d1["chiral_cs_ptep"]["scan_1d"] if r["broken_pt"]]
    assert len(cpx_rows) >= 5 and max(abs(r["a1"] - 0.5) for r in cpx_rows) < 5e-4
    assert d1["chiral_cs_ptep"]["ghost_Kcov_dist_T1e3"] > 1.0
    assert d1["cclp_rotational_lifting"]["equal_025_025"]["su2_L_rel_diff"] < 1e-4
    assert d1["cclp_rotational_lifting"]["unequal_020_035"]["lifting_mag"] > 0.20

    # 3. Gate P9-02 raw-array recomputations
    vc = d2["vacuum_black_resonator_tower"]["crossings"]
    assert abs(vc["l1_boost_(1,0)"]["Om_H_c"] - 1.0) < 1e-6
    assert abs(vc["l2_br_(1,1)"]["a_c"] - vc["l2_br_(2,0)"]["a_c"]) < 1e-6
    assert vc["l1_boost_(1,0)"]["a_c"] < vc["l2_br_(1,1)"]["a_c"] < vc["l3_br_(2,1)"]["a_c"] < vc["l4_br_(2,2)"]["a_c"]
    # Recompute 5-corner R_xi spreads from raw corners!
    for blk in (d2["vacuum_black_resonator_tower"]["l2_rxi_5corner"], d2["charged_l2_black_resonator"]["rxi_5corner"]):
        cs = blk["corners"]
        assert len(cs) == 5
        sp_raw = max(abs(r["lam_re"] - cs[0]["lam_re"]) for r in cs)
        assert sp_raw < 1e-4 and abs(sp_raw - blk["spread"]) < 1e-12
    assert d2["vacuum_black_resonator_tower"]["l2_ghost_Kcov_dist"] > 0.5
    assert abs(d2["charged_l2_black_resonator"]["crossing_11"]["a_c"] - d2["charged_l2_black_resonator"]["crossing_20"]["a_c"]) < 1e-6
    un_s = d2["charged_l2_black_resonator"]["unequal_spin_breaking"]["sectors"]
    assert un_s["+2,0"]["lam_re"] < 0.0 < un_s["0,+2"]["lam_re"] < 0.90
    for tag in ("+2,0", "+1,+1", "0,+2"):
        assert un_s[tag]["r_peak"] < 3.0 and un_s[tag]["B_res"] < 1e-3
    for row in d2["stationary_nt0_ptep_audit"]["grid_tests"]:
        assert row["n_subcontinuum_cpx"] == 0
    for lbl_n, srow in d2["stationary_nt0_ptep_audit"]["near_extremal_116bps_audit"]["sectors"].items():
        assert srow["n_subcontinuum_cpx"] == 0

    # 4. Gate P9-03 raw-array recomputations
    pi3 = d3["pinned_sign_intertwining"]
    assert pi3["pinned_(+1,+1,+1)"]["err_R"] < 1e-11 and pi3["pinned_(+1,+1,+1)"]["err_intertw"] < 1e-12
    for wk in ("wrong_F_(+1,-1,+1)", "wrong_A_(+1,+1,-1)", "wrong_g_(-1,+1,+1)"):
        assert pi3[wk]["err_R"] > 0.25 and pi3[wk]["err_intertw"] > 0.03
    rb3 = d3["real_near_bps_unequal"]
    assert 7.85 < rb3["horizon_su111_n32"]["abs_over_TH"] < 7.95 and rb3["horizon_su111_n32"]["gtr"] < 1e-5
    assert len(rb3["bulk_2d_tower"]) == 5
    for tr in rb3["bulk_2d_tower"]:
        assert tr["T_1e3"]["abs_lam"] < 0.65 * tr["T_3e3"]["abs_lam"] and tr["T_1e3"]["gtr"] < 2e-3
    assert rb3["equal_vs_unequal_split"]["equal_rel_diff"] < 5e-4
    assert rb3["equal_vs_unequal_split"]["unequal_rel_split"] > 0.04
    assert all(r["abs_lam"] < 0.12 and r["gtr"] < 5e-3 and r["r_peak"] < 4.0 for r in rb3["complete_matsubara_m32_m12"])
    cs3 = d3["complex_susy_cclp_saddle"]
    assert cs3["holonomy_err"] < 1e-8 and cs3["einstein_err"] < 1e-13
    assert 5.15 < cs3["sectors"]["SU111_(+1/2,+1/2)_n32"]["abs_over_TH"] < 5.40
    assert cs3["sectors"]["bulk_(-3/2,-1/2)_n12"]["abs_lam"] < 0.06
    assert cs3["sectors"]["anti_(-1/2,-1/2)_n12"]["abs_lam"] > 0.70

    # 5. Gate P9-04 cross-gate checks & BMPV regulator limit
    assert d4["bmpv_regulator_check"]["rel_err"] < 1e-6
    assert len(d4["master_ledger_papers_I_to_IX"]) == 9
    print("  [ARCHIVED] All 5 archived Paper IX JSONs + raw-array recomputations + cross-gate checks PASSED!")


def _run_py(script: str, extra_args: list[str]):
    cmd = [sys.executable, str(SRC_DIR / script)] + extra_args
    res = subprocess.run(cmd, cwd=str(REPO_DIR))
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive-only", action="store_true")
    ap.add_argument("--verify-fast", action="store_true")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    print("=" * 78)
    print("PAPER IX MASTER VERIFICATION SUITE (5D CCLP Non-Axisymmetric 1-Loop QG)")
    print("=" * 78)

    if args.full:
        _run_py("p9_00_5d_general_m_dewitt_core.py", [])
        _run_py("p9_01_5d_cs_chiral_splitting_and_1d_ode.py", [])
        _run_py("p9_02_5d_black_resonator_onset_and_ptep_audit.py", [])
        _run_py("p9_03_5d_nonaxisym_116bps_gravitino_tower.py", [])
        _run_py("p9_04_analytic_5d_cs_thermo_and_ledger.py", [])
        _run_py("p9_05_render_figure.py", [])
    elif args.verify_fast:
        _run_py("p9_00_5d_general_m_dewitt_core.py", ["--fast", "--no-write"])
        _run_py("p9_01_5d_cs_chiral_splitting_and_1d_ode.py", ["--fast", "--no-write"])
        _run_py("p9_02_5d_black_resonator_onset_and_ptep_audit.py", ["--fast", "--no-write"])
        _run_py("p9_03_5d_nonaxisym_116bps_gravitino_tower.py", ["--fast", "--no-write"])
        _run_py("p9_04_analytic_5d_cs_thermo_and_ledger.py", ["--no-write"])

    verify_archived_datasets()
    verify_sha256_manifest()
    print(f"ALL PAPER IX VERIFICATION GATES PASSED in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
