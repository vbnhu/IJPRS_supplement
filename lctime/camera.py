"""Pix4D perspective camera model (Brown K1-K3, T1-T2), pixel coordinates with edge origin."""
import numpy as np
from scipy.linalg import rq

PX_PER_MM = 9504 / 35.0


def intr_from_mm(d):
    return np.array([d['F'] * PX_PER_MM, d['Px'] * PX_PER_MM, d['Py'] * PX_PER_MM, d['K1'], d['K2'], d['K3'], d['T1'], d['T2']])


def distort(xn, yn, k):
    r2 = xn * xn + yn * yn; rad = 1 + k[3] * r2 + k[4] * r2 ** 2 + k[5] * r2 ** 3
    dx = 2 * k[6] * xn * yn + k[7] * (r2 + 2 * xn * xn); dy = k[6] * (r2 + 2 * yn * yn) + 2 * k[7] * xn * yn
    return xn * rad + dx, yn * rad + dy


def undistort(xd, yd, k, iters=10):
    xu, yu = xd.copy(), yd.copy()
    for _ in range(iters):
        r2 = xu * xu + yu * yu; rad = 1 + k[3] * r2 + k[4] * r2 ** 2 + k[5] * r2 ** 3
        dx = 2 * k[6] * xu * yu + k[7] * (r2 + 2 * xu * xu); dy = k[6] * (r2 + 2 * yu * yu) + 2 * k[7] * xu * yu
        xu, yu = (xd - dx) / rad, (yd - dy) / rad
    return xu, yu


def project(Xc, k):
    xn, yn = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
    xd, yd = distort(xn, yn, k)
    return np.column_stack([k[1] + k[0] * xd, k[2] + k[0] * yd])


def pose_from_pmatrix(P, offset):
    # C is in the run's local frame (UTM - offset); C + offset = UTM.
    K, R = rq(P[:, :3]); S = np.diag(np.sign(np.diag(K))); R = S @ R
    if np.linalg.det(R) < 0:
        R = -R
    C = -np.linalg.solve(P[:, :3], P[:, 3])
    return R, C
