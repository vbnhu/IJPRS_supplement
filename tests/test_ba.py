import numpy as np
from lctime.ba import adjust
from lctime.camera import project
from lctime.tiepoints import TiePoints

F, CX, CY = 6263.7, 4749.0, 3177.7
K_TRUE = np.array([F, CX, CY, -0.00785, 0.01508, -0.01363, 0.00027, 0.00024])

class StripTrack:
    """Two (or more) straight N/S strips at 300 m; strip s flies north if s even, south if odd; 16 m/s."""
    def __init__(self, n_strips=4, v=16.0, sep=166.0, T=40.0):
        self.n, self.v, self.sep, self.T = n_strips, v, sep, T
    def centres(self, t):
        t = np.atleast_1d(np.asarray(t, float)); s = np.floor(t / 100.0); u = t - 100.0 * s
        y = np.where(s % 2 == 0, u * self.v, (self.T - u) * self.v)
        return np.column_stack([s * self.sep, y, 300.0 + 0 * t])
    def velocity(self, t, h=0.005):
        return (self.centres(t + h) - self.centres(t - h)) / (2 * h)

def _rot_heading(north):
    return np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]]) if north else np.array([[-1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]])

def _scene(L_true=0.0972, strips=(0, 1, 2, 3), seed=0, tail_frac=0.0, noise=0.3):
    rng = np.random.default_rng(seed); tr = StripTrack()
    t = np.concatenate([100.0 * s + np.arange(0.0, 40.0, 4.0) for s in strips])
    C = tr.centres(t + L_true); north = (np.floor(t / 100.0) % 2) == 0
    R = np.array([_rot_heading(n) for n in north])
    t_tag = t.copy()
    if tail_frac > 0:                                            # some photos with a much larger latency
        bad = rng.random(len(t)) < tail_frac; t_tag[bad] -= 0.06
    P = np.column_stack([rng.uniform(-150, 3 * 166 + 150, 6000), rng.uniform(-150, 790, 6000), rng.normal(0, 25, 6000)])
    pid, img, uv = [], [], []
    for i in range(len(t)):
        Xc = (P - C[i]) @ R[i].T; q = project(Xc, K_TRUE)
        rn = np.hypot(Xc[:, 0], Xc[:, 1]) / np.maximum(Xc[:, 2], 1e-9)          # undistorted ray radius
        vis = (Xc[:, 2] > 0) & (rn <= 1.02 * np.hypot(4752.0, 3168.0) / 6263.7) & (q[:, 0] > 0) & (q[:, 0] < 9504) & (q[:, 1] > 0) & (q[:, 1] < 6336)  # physical field only
        pid.append(np.flatnonzero(vis)); img.append(np.full(vis.sum(), i)); uv.append(q[vis] + rng.normal(0, noise, (vis.sum(), 2)))
    pid, img, uv = np.concatenate(pid), np.concatenate(img), np.concatenate(uv)
    st = np.lexsort((img, pid)); pid, img, uv = pid[st], img[st], uv[st]
    u, c = np.unique(pid, return_counts=True); keep = np.isin(pid, u[c >= 3])
    tp = TiePoints(pid[keep], img[keep], uv[keep], [f'IMG{i}' for i in range(len(t))])
    return tr, t_tag, R, C, P, tp

def _start(tr, t_tag, R, tp, P):
    from scipy.spatial.transform import Rotation as Rot
    rng = np.random.default_rng(1)
    R0 = np.array([Rot.from_rotvec(rng.normal(0, np.radians(0.1), 3)).as_matrix() @ r for r in R])
    k0 = K_TRUE.copy(); k0[0] += 5; k0[2] += 3
    u = np.unique(tp.pid); tp.points_index = np.searchsorted(u, tp.pid)
    X0 = P[u] + rng.normal(0, 0.2, (len(u), 3))
    return R0, tr.centres(t_tag), k0, X0

def test_recovers_latency_with_opposing_strips():
    tr, t_tag, R, C, P, tp = _scene()
    R0, C0, k0, X0 = _start(tr, t_tag, R, tp, P)
    r = adjust(tp, R0, C0, k0, X0, t_tag, tr, np.zeros(3), L0=0.0)
    print(f'opposing: L {r.L * 1e3:.3f} ms, sigma_L {r.sigma_L * 1e3:.3f} ms, corr(L,cy) {r.corr_L_cy:+.3f}, '
          f'corr(L,cx) {r.corr_L_cx:+.3f}, sigma0 {r.sigma0:.3f}, it {r.iterations}')
    assert abs(r.L - 0.0972) < 0.002 and r.sigma_L < 0.003

def test_converges_from_wrong_starts():
    tr, t_tag, R, C, P, tp = _scene()
    Ls = []
    for L0 in (-0.1, 0.0972, 0.3):
        R0, C0, k0, X0 = _start(tr, t_tag, R, tp, P)
        Ls.append(adjust(tp, R0, C0, k0, X0, t_tag, tr, np.zeros(3), L0=L0).L)
    print('wrong starts L [ms]:', np.round(np.array(Ls) * 1e3, 4))
    assert np.ptp(Ls) < 0.001

def test_single_direction_is_degenerate():
    """Without ground control, a single flight direction makes L exactly degenerate with a rigid along-track
    translation of the whole block (dL, every C and X shifted by v dL) -- not with cy.  L must be flagged
    non-estimable (sigma_L inf or > 100x the two-direction sigma_L); with both directions it is estimable."""
    tr, t_tag, R, C, P, tp = _scene(strips=(0, 2))
    R0, C0, k0, X0 = _start(tr, t_tag, R, tp, P)
    one = adjust(tp, R0, C0, k0, X0, t_tag, tr, np.zeros(3), L0=0.0)
    tr2, t2, R2, C2, P2, tp2 = _scene()
    a, b, c, d = _start(tr2, t2, R2, tp2, P2)
    both = adjust(tp2, a, b, c, d, t2, tr2, np.zeros(3), L0=0.0)
    print(f'single: sigma_L {one.sigma_L * 1e3:.3f} ms corr(L,cy) {one.corr_L_cy:+.4f}; '
          f'both: sigma_L {both.sigma_L * 1e3:.3f} ms corr(L,cy) {both.corr_L_cy:+.4f}')
    assert np.isinf(one.sigma_L) or one.sigma_L > 100 * both.sigma_L
    assert np.isfinite(both.sigma_L) and both.sigma_L < 0.003

def test_tail_photos_do_not_bias_latency():
    tr, t_tag, R, C, P, tp = _scene(tail_frac=0.03, seed=3)
    R0, C0, k0, X0 = _start(tr, t_tag, R, tp, P)
    r = adjust(tp, R0, C0, k0, X0, t_tag, tr, np.zeros(3), L0=0.0)
    print(f'tail: L {r.L * 1e3:.3f} ms')
    assert abs(r.L - 0.0972) < 0.003


def test_jacobians_match_finite_differences():
    """Every column block of the (unweighted) Jacobian against central differences of the residual,
    perturbing the state through the same retraction the solver uses (left rotation perturbation)."""
    from lctime import ba
    tr, t_tag, R, C, P, tp = _scene(strips=(0, 1))
    R0, C0, k0, X0 = _start(tr, t_tag, R, tp, P)
    sel = np.isin(tp.points_index, np.arange(0, len(X0), 97))          # a few dozen points, all their observations
    u, pi = np.unique(tp.points_index[sel], return_inverse=True)
    small = TiePoints(tp.pid[sel], tp.img[sel], tp.uv[sel], tp.names, pi)
    X0 = X0[u]; m, n = len(R0), len(X0); L0 = 0.05
    sig = np.array([0.02, 0.02, 0.03]); off = np.array([1.0, -2.0, 0.5])
    lin = ba._linearise(small, R0, C0, k0, X0, L0, t_tag, tr, off, sig, (1e9, 1e9))
    J = np.hstack([lin['Jc'].toarray(), lin['Jp'].toarray()])             # d prediction / d [cams, k, L, points]
    nc = 6 * m + 9
    rng = np.random.default_rng(7)
    scale = np.concatenate([np.tile([1e-6] * 3 + [1e-4] * 3, m), [1e-3] * 3 + [1e-7] * 5, [1e-5], [1e-4] * (3 * n)])
    cols = {'theta': [6 * i + a for i in range(m) for a in range(3)], 'C': [6 * i + 3 + a for i in range(m) for a in range(3)],
            'k': list(range(6 * m, 6 * m + 8)), 'L': [6 * m + 8], 'X': list(range(nc, nc + 3 * n))}
    for name, cl in cols.items():
        cl = rng.choice(cl, min(len(cl), 12), replace=False)
        for c in cl:
            d = np.zeros(nc + 3 * n); d[c] = scale[c]
            rp = ba._residual_vector(small, *ba._retract(R0, C0, k0, X0, L0, d[:nc], d[nc:]), t_tag, tr, off, sig)
            rm = ba._residual_vector(small, *ba._retract(R0, C0, k0, X0, L0, -d[:nc], -d[nc:]), t_tag, tr, off, sig)
            num = -(rp - rm) / (2 * scale[c])                              # residual = obs - pred  ->  J = -dr/dx
            ana = J[:, c]
            assert np.abs(num - ana).max() <= 1e-4 * max(np.abs(ana).max(), 1.0), (name, c, np.abs(num - ana).max(), np.abs(ana).max())


def test_single_direction_latency_not_estimable():
    """With camera-centre priors as the only datum, a single flight direction has the exact null direction
    (dL, all C and X shifted by v dL along track): L must be reported as not estimable, not with a finite sigma."""
    tr, t_tag, R, C, P, tp = _scene(strips=(0, 2))
    R0, C0, k0, X0 = _start(tr, t_tag, R, tp, P)
    one = adjust(tp, R0, C0, k0, X0, t_tag, tr, np.zeros(3), L0=0.0)
    assert np.isinf(one.sigma_L) and np.isnan(one.corr_L_cy)
    assert one.sigma0 < 0.35                                    # the fit itself is fine (noise 0.3 px)
