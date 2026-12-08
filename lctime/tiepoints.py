"""Image observations sorted by point ID, and multi-view triangulation."""
from dataclasses import dataclass, field
import numpy as np
from .camera import undistort


@dataclass
class TiePoints:
    pid: np.ndarray
    img: np.ndarray
    uv: np.ndarray
    names: list
    points_index: np.ndarray = field(default=None)


def _counts(pid):
    st = np.r_[0, np.flatnonzero(np.diff(pid)) + 1]; return st, np.diff(np.r_[st, len(pid)])


def triangulate(tp, R, C, k):
    xn, yn = undistort((tp.uv[:, 0] - k[1]) / k[0], (tp.uv[:, 1] - k[2]) / k[0], k)
    st, cnt = _counts(tp.pid); X = np.zeros((len(st), 3))
    Pn = np.concatenate([R, -np.einsum('mij,mj->mi', R, C)[:, :, None]], axis=2)       # normalised cameras [R | -RC]
    for n in np.unique(cnt):
        s0 = st[cnt == n]; I = s0[:, None] + np.arange(n); Pm = Pn[tp.img[I]]
        u, v = xn[I], yn[I]
        A = np.concatenate([u[..., None] * Pm[:, :, 2] - Pm[:, :, 0], v[..., None] * Pm[:, :, 2] - Pm[:, :, 1]], axis=1)
        Xh = np.linalg.svd(A)[2][:, -1]; X[cnt == n] = Xh[:, :3] / Xh[:, 3:4]
    tp.points_index = np.repeat(np.arange(len(st)), cnt)
    return X
