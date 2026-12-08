"""Reproduce the free-interior-orientation, measured-tie-point rows of Table 3."""
import argparse
import glob
import json
from pathlib import Path
import numpy as np

from lctime import data
from lctime.data import FixedCentres, geotags
from lctime.camera import pose_from_pmatrix, intr_from_mm, project, PX_PER_MM
from lctime.tiepoints import TiePoints, triangulate
from lctime.ba import adjust


def run_block(name, proj, base, tag, H_ref, excl=(), scales=(0.3, 1.0, 3.0, 10.0), sig_px_list=(1.0,), max_iter=45):
    p4 = data.read_pix4d(f'{proj}/{base}_unz')
    off = p4['offset']
    g0, g1 = geotags(proj, base), geotags(proj, tag)
    sel = [i for i, n in enumerate(p4['names']) if n in g0 and n in g1]
    names = [p4['names'][i] for i in sel]
    pos = {n.split('.')[0]: i for i, n in enumerate(names)}
    RC = [pose_from_pmatrix(p4['P'][i], off) for i in sel]
    R = np.array([r for r, _ in RC])
    Cp = np.array([c for _, c in RC])
    C0 = np.array([g0[n] for n in names]) - off
    C1 = np.array([g1[n] for n in names]) - off
    k = intr_from_mm(p4['intr_mm'])
    m = len(names)

    pid, img, xy = [], [], []
    cur = -1
    gp, gi, gxy = [], [], []
    for l in open(glob.glob(f'{proj}/{base}_unz/params/*_tp_bingo.txt')[0]):
        q = l.split()
        if len(q) == 2:
            cur = pos.get(q[0], -1)
        elif len(q) == 3 and cur >= 0:
            if q[0].startswith('GCP_'):
                gp.append(int(q[0][4:]))
                gi.append(cur)
                gxy.append((float(q[1]), float(q[2])))
            else:
                pid.append(int(q[0]))
                img.append(cur)
                xy.append((float(q[1]), float(q[2])))
    pid, img, xy = np.array(pid), np.array(img), np.array(xy)
    o = np.lexsort((img, pid))
    pid, img, xy = pid[o], img[o], xy[o]
    u_, c_ = np.unique(pid, return_counts=True)
    keep = np.isin(pid, u_[c_ >= 3])
    pid, img, xy = pid[keep], img[keep], xy[keep]

    def make(flip):
        uv = np.column_stack([4752.0 + xy[:, 0] * PX_PER_MM, 3168.0 + (-1 if flip else 1) * xy[:, 1] * PX_PER_MM])
        tp_ = TiePoints(pid, img, uv, names)
        X_ = triangulate(tp_, R, Cp, k)
        Xc_ = np.einsum('nij,nj->ni', R[tp_.img], X_[tp_.points_index] - Cp[tp_.img])
        return tp_, X_, np.sqrt(((tp_.uv - project(Xc_, k)) ** 2).sum(1))

    c0, c1 = make(True), make(False)
    flip = np.median(c0[2]) < np.median(c1[2])
    tp, X0, _ = c0 if flip else c1

    gp, gi, gxy = np.array(gp), np.array(gi), np.array(gxy)
    o = np.lexsort((gi, gp))
    gp, gi, gxy = gp[o], gi[o], gxy[o]

    def p4cp(t):
        d_ = {}
        for l in open(glob.glob(f'{proj}/{t}_unz/params/*_measured_estimated_gcps_position.txt')[0]).read().splitlines()[1:]:
            q = [x.strip() for x in l.split(',')]
            if int(q[8]) > 0 and q[0].isdigit():
                d_[int(q[0])] = np.array(q[4:7], float)
        return d_

    pa, pb = p4cp(base), p4cp(tag)
    u_, c_ = np.unique(gp, return_counts=True)
    good = {int(i) for i, n in zip(u_, c_) if n >= 3 and i in pa and i in pb and i not in set(excl)}
    kk = np.isin(gp, list(good))
    gp, gi, gxy = gp[kk], gi[kk], gxy[kk]
    guv = np.column_stack([4752.0 + gxy[:, 0] * PX_PER_MM, 3168.0 + (-1 if flip else 1) * gxy[:, 1] * PX_PER_MM])

    def checkpoints(r):
        t = TiePoints(gp, gi, guv, names)
        return triangulate(t, r.R, r.C, r.intr)

    # Eq. (4) prediction with image orientations of unshifted block
    d = C1 - C0
    ex, ey = R[:, 0, :], -R[:, 1, :]
    A = np.zeros((2 * m, 4))
    A[0::2, 0] = 1
    A[1::2, 1] = 1
    A[0::2, 2] = ey[:, 0]
    A[1::2, 2] = ey[:, 1]
    A[0::2, 3] = ex[:, 0]
    A[1::2, 3] = ex[:, 1]
    coef = np.linalg.lstsq(A, d[:, :2].ravel(), rcond=None)[0]
    tpred = coef[:2] * 100
    pcy = -coef[2] * k[0] / H_ref
    n_per_img = len(tp.pid) / m
    z_sd = float(X0[:, 2].std())

    print(f'\n=== {name} ({tag}-{base}): {m} imgs, {len(X0)} pts, {n_per_img:.1f} pts/img, H_ref={H_ref} m, z_sd={z_sd:.1f} m, t_pred=({tpred[0]:+.2f},{tpred[1]:+.2f}) cm, dcy_pred={pcy:+.2f} px ===')
    print(' sig_px | sig_C H/V [cm] | Lambda_nom | rho   | S_tp [%] | S_cp [%] | map_U [cm] | cam_res_H [cm] | cam_res_U [cm] | reproj_med [px] | it')

    rows = []
    for sig_px in sig_px_list:
        for sc in scales:
            # Effective sigma_c in lctime.ba (which assumes image coords have sigma=1 px):
            # weighting image obs at sig_px is equivalent to scaling sigma_c by 1/sig_px
            sig_c_phys = sc * np.array([0.02, 0.02, 0.03])
            sig_c_eff = sig_c_phys / sig_px
            kw = dict(sigma_c=sig_c_eff, huber_px=1.0, huber_prior=np.inf, fix_intr=(8,), max_iter=max_iter)
            a = adjust(tp, R.copy(), C0.copy(), k.copy(), X0.copy(), np.zeros(m), FixedCentres(C0), np.zeros(3), L0=0.0, **kw)
            b = adjust(tp, a.R.copy(), C1.copy(), a.intr.copy(), a.X.copy(), np.zeros(m), FixedCentres(C1), np.zeros(3), L0=0.0, **kw)
            ok = np.linalg.norm(b.X - a.X, axis=1) < 5.0
            dX = (b.X - a.X)[ok] * 100
            mean = dX.mean(0)
            s_tp = float(100 * (tpred @ mean[:2]) / (tpred @ tpred))
            dG = (checkpoints(b) - checkpoints(a)) * 100
            gm = dG.mean(0)
            s_cp = float(100 * (tpred @ gm[:2]) / (tpred @ tpred))
            dcy = float(b.intr[2] - a.intr[2])
            rho = float(dcy / pcy)
            dA, dB = (a.C - C0) * 100, (b.C - C1) * 100
            cam_h = float(np.sqrt(((dB[:, :2]) ** 2).sum(1).mean()))
            cam_h_un = float(np.sqrt(((dA[:, :2]) ** 2).sum(1).mean()))
            cam_u = float(dB[:, 2].std())
            cam_u_un = float(dA[:, 2].std())
            ea = project(np.einsum('nij,nj->ni', a.R[tp.img], a.X[tp.points_index] - a.C[tp.img]), a.intr) - tp.uv
            eb = project(np.einsum('nij,nj->ni', b.R[tp.img], b.X[tp.points_index] - b.C[tp.img]), b.intr) - tp.uv
            rm_a = float(np.median(np.hypot(ea[:, 0], ea[:, 1])))
            rm_b = float(np.median(np.hypot(eb[:, 0], eb[:, 1])))
            lam = float(np.sqrt(n_per_img) * (sig_c_phys[0] / sig_px) * (k[0] * z_sd / (H_ref ** 2)))
            print(f' {sig_px:6.2f} | {sig_c_phys[0]*100:5.1f} / {sig_c_phys[2]*100:4.1f}   | {lam:10.3f} | {rho:5.3f} | '
                  f'{s_tp:8.1f} | {s_cp:8.1f} | {gm[2]:+10.2f} | {cam_h_un:5.1f} -> {cam_h:5.1f} | {cam_u_un:4.1f} -> {cam_u:4.1f} | '
                  f'{rm_a:.3f} -> {rm_b:.3f} | {a.iterations}/{b.iterations} {a.stop_reason}/{b.stop_reason}', flush=True)
            rows.append(dict(
                block=name, sig_px=sig_px, sig_h_cm=sig_c_phys[0]*100, sig_v_cm=sig_c_phys[2]*100,
                lambda_nom=lam, rho=rho, dcy=dcy, s_tp=s_tp, s_cp=s_cp,
                map_tp=mean.tolist(), map_cp=gm.tolist(),
                cam_h_un_cm=cam_h_un, cam_h_sh_cm=cam_h, cam_u_un_cm=cam_u_un, cam_u_sh_cm=cam_u,
                reproj_med_un=rm_a, reproj_med_sh=rm_b, it_a=a.iterations, it_b=b.iterations, stop_a=a.stop_reason, stop_b=b.stop_reason
            ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Directory containing run exports and geotag files")
    parser.add_argument("block", choices=["grid", "hills"])
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--horizontal-cm", type=float, help="Run one horizontal prior SD instead of the paper sweep")
    parser.add_argument("--image-sigma", type=float, default=1.0, help="Pixel SD for a single-prior run")
    parser.add_argument("--output", type=Path, help="Optional JSON results file")
    args = parser.parse_args()
    if args.max_iter < 1 or args.image_sigma <= 0 or (args.horizontal_cm is not None and args.horizontal_cm <= 0):
        parser.error("Iteration limit and standard deviations must be positive.")
    if args.horizontal_cm is None and args.image_sigma != 1.0:
        parser.error("--image-sigma requires --horizontal-cm.")
    if args.block == "grid":
        block, base, shifted, height, excluded = "G22_EW", "H2", "H5", 246.0, ()
        settings = [([0.3, 1, 3, 10], 1.0), ([1], 0.5)]
    else:
        block, base, shifted, height, excluded = "F6", "A1", "A3", 303.0, (91,)
        settings = [([0.3, 1, 3], 1.0)]
    if args.horizontal_cm is not None:
        settings = [([args.horizontal_cm / 2], args.image_sigma)]
    rows = []
    for scales, image_sigma in settings:
        rows.extend(run_block(block, args.project, base, shifted, height, excluded, scales,
                              (image_sigma,), args.max_iter))
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    if any(row[key] != "converged" for row in rows for key in ("stop_a", "stop_b")):
        raise SystemExit("At least one adjustment did not converge. Check the printed stopping reasons.")


if __name__ == "__main__":
    main()
