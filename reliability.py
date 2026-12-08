"""Exact Baarda/Foerstner local redundancy numbers and Minimal Detectable Biases (MDB)
for GNSS camera-position observations in self-calibrating bundle adjustment.

Uses the exact Schur-complement reduced normal matrix S = Hcc - W V^-1 W^T from lctime.ba
on the G22 E-W block (405 images, ~253 image points/image, all 8 IO free, latency fixed).
Sweeps horizontal/vertical prior standard deviations from Pix4D-equivalent firm priors
(0.6/0.6/0.9 cm) through nominal PPK (2/2/3 cm) to loose priors (6/6/9, 20/20/30 cm).
"""
import argparse
import glob
import json
from pathlib import Path
import numpy as np
import scipy.linalg as sla

from lctime import data
from lctime.data import FixedCentres, geotags
from lctime.camera import pose_from_pmatrix, intr_from_mm, project
from lctime.tiepoints import TiePoints
from lctime.ba import _linearise, _normal, _fix_intr, _schur

BASE, TAG = 'H2', 'H5'
NP = 3000
SCALES = [0.1, 0.3, 1.0, 3.0, 10.0]   # multiplies [2, 2, 3] cm at 1 px
DELTA0 = 4.129                        # Baarda non-centrality parameter (alpha=0.001, beta=0.80)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Grid project containing H2 and H5")
    parser.add_argument("--output", type=Path, help="Optional JSON results file")
    args = parser.parse_args()
    rng = np.random.default_rng(1)
    p4 = data.read_pix4d(args.project / f'{BASE}_unz')
    off = p4['offset']
    g0, g1 = geotags(args.project, BASE), geotags(args.project, TAG)
    sel = [i for i, n in enumerate(p4['names']) if n in g0 and n in g1]
    names = [p4['names'][i] for i in sel]
    o = np.argsort(names)
    sel = [sel[i] for i in o]
    names = [names[i] for i in o]
    R = np.array([pose_from_pmatrix(p4['P'][i], off)[0] for i in sel])
    C0 = np.array([g0[n][:3] for n in names]) - off
    C50 = np.array([g1[n][:3] for n in names]) - off
    V = (C50 - C0) / 0.05
    vg_med = float(np.median(np.linalg.norm(V[:, :2], axis=1)))
    m = len(names)
    k = intr_from_mm(p4['intr_mm'])

    pts = np.loadtxt(glob.glob(f'{args.project}/{BASE}_unz/params/*_result_point_uncertainties.csv')[0], delimiter=',', skiprows=1)
    pts = pts[pts[:, 5] < 0.10]
    X = pts[rng.permutation(len(pts))[:NP], :3] - off

    pid, img, uv = [], [], []
    for i in range(m):
        Xc = (X - C0[i]) @ R[i].T
        q = project(Xc, k)
        rn = np.hypot(Xc[:, 0], Xc[:, 1]) / np.maximum(Xc[:, 2], 1e-9)
        vis = (Xc[:, 2] > 0) & (rn <= 1.02 * np.hypot(4752.0, 3168.0) / k[0]) & (q[:, 0] > 0) & (q[:, 0] < 9504) & (q[:, 1] > 0) & (q[:, 1] < 6336)
        pid.append(np.flatnonzero(vis))
        img.append(np.full(vis.sum(), i))
        uv.append(q[vis])
    pid, img, uv = np.concatenate(pid), np.concatenate(img), np.concatenate(uv)
    oo = np.lexsort((img, pid))
    pid, img, uv = pid[oo], img[oo], uv[oo]
    u_, c_ = np.unique(pid, return_counts=True)
    keep = np.isin(pid, u_[c_ >= 3])
    tp = TiePoints(pid[keep], img[keep], uv[keep], names)
    u_ = np.unique(tp.pid)
    tp.points_index = np.searchsorted(u_, tp.pid)
    Xt = X[u_]

    # Unit along-track horizontal vector for each image
    vh = V[:, :2]
    vh_unit = vh / np.maximum(np.linalg.norm(vh, axis=1, keepdims=True), 1e-9)

    print(f'G22 E-W ({BASE}/{TAG}): {m} images, {len(Xt)} points, {len(tp.pid)/m:.1f} image pts/img, median ground speed {vg_med:.2f} m/s')
    print(f'Baarda MDB uses delta0 = {DELTA0:.3f} (alpha=0.001, beta=0.80); sigma_x = 1.0 px')
    print(' scale | sigma_C H/V [cm] | r_along med (p10-p90) | r_cross med | r_up med | MDB_along [cm] | MDB_time [ms] | MDB_up [cm]')

    results = []
    for sc in SCALES:
        sig = sc * np.array([0.02, 0.02, 0.03])
        lin = _linearise(tp, R, C0, k, Xt, 0.0, np.zeros(m), FixedCentres(C0), np.zeros(3), sig, (np.inf, np.inf))
        ne = _normal(lin)
        ne = _fix_intr(ne, m, (8,))
        S, _, _ = _schur(ne, 0.0)
        # Drop the fixed latency row/col (last entry) so S_sub is strictly SPD
        S_sub = S[:-1, :-1]
        # Invert S_sub with Jacobi scaling for numerical stability
        d = np.sqrt(np.maximum(np.diag(S_sub), 1e-300))
        Ss = S_sub / d[:, None] / d[None, :]
        L_chol, lower = sla.cho_factor(Ss)
        Q_s = sla.cho_solve((L_chol, lower), np.eye(len(S_sub)))
        Q = Q_s / d[:, None] / d[None, :]

        r_along = np.empty(m)
        r_cross = np.empty(m)
        r_up = np.empty(m)
        for i in range(m):
            idx = 6 * i + 3
            Q_Ci = Q[idx:idx + 3, idx:idx + 3]
            # For independent prior P_i = diag(1/sig_x^2, 1/sig_y^2, 1/sig_z^2),
            # the redundancy matrix for camera i's 3-D prior is R_i = I - P_i^{1/2} Q_Ci P_i^{1/2}.
            # Along horizontal unit vector e (with isotropic horizontal prior sig_h):
            # r_e = 1 - (e^T Q_Ci[:2,:2] e) / sig_h^2
            ea = vh_unit[i]
            ec = np.array([-ea[1], ea[0]])
            r_along[i] = 1.0 - float(ea @ Q_Ci[:2, :2] @ ea) / (sig[0] ** 2)
            r_cross[i] = 1.0 - float(ec @ Q_Ci[:2, :2] @ ec) / (sig[0] ** 2)
            r_up[i] = 1.0 - float(Q_Ci[2, 2]) / (sig[2] ** 2)

        ra_med = float(np.median(r_along))
        ra_p10, ra_p90 = float(np.percentile(r_along, 10)), float(np.percentile(r_along, 90))
        rc_med = float(np.median(r_cross))
        ru_med = float(np.median(r_up))
        mdb_along_cm = float(DELTA0 * (sig[0] * 100) / np.sqrt(max(ra_med, 1e-12)))
        mdb_time_ms = float(mdb_along_cm / 100.0 / vg_med * 1000.0)
        mdb_up_cm = float(DELTA0 * (sig[2] * 100) / np.sqrt(max(ru_med, 1e-12)))

        print(f' {sc:5.2f} | {sig[0]*100:5.1f} / {sig[2]*100:4.1f}     | '
              f'{ra_med:5.3f} ({ra_p10:.3f}-{ra_p90:.3f})   | {rc_med:11.3f} | {ru_med:8.3f} | '
              f'{mdb_along_cm:14.1f} | {mdb_time_ms:13.1f} | {mdb_up_cm:11.1f}')
        results.append(dict(
            scale=sc, sigma_h_cm=sig[0]*100, sigma_v_cm=sig[2]*100,
            r_along_med=ra_med, r_along_p10=ra_p10, r_along_p90=ra_p90,
            r_cross_med=rc_med, r_up_med=ru_med,
            mdb_along_cm=mdb_along_cm, mdb_time_ms=mdb_time_ms, mdb_up_cm=mdb_up_cm
        ))

    if args.output:
        summary = dict(block="G22_EW", m=m, n_pts=len(Xt), pts_per_img=len(tp.pid)/m,
                       vg_med=vg_med, delta0=DELTA0, rows=results)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
