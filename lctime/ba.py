"""Stage 2: self-calibrating bundle adjustment with the trigger->exposure latency L as a global unknown.

Model, per observation j of point p in image i:  u_j = project(R_i (X_p - C_i), k).
Camera-centre prior, per image:  r_c = (track.centres(t_i + L) - offset - C_i) / sigma_c.
Image residual r = uv - project(...), Huber-weighted (threshold huber_px on the 2-D residual norm, IRLS).
The prior is Huber-weighted too (threshold huber_prior on the norm of the sigma-normalised 3-vector), so
tail photos (a much larger latency -> prior off by ~1 m) do not bias L; huber_prior=inf restores least squares.
Cameras whose start pose is grossly wrong (median image residual > _GROSS_PX) are re-initialised by resection.
The covariance is a pseudo-inverse of the reduced system; sigma_L = inf (corr = nan) if L is not estimable.

Unknown order in the reduced (camera) system: [image 0: dtheta(3), dC(3)], ..., [image m-1], [dk (8)], [dL]
(nc = 6 m + 9); rotations use the left perturbation R <- exp([dtheta]x) R.  Points dX (3 each) are
eliminated with the Schur complement; Levenberg-Marquardt (Marquardt diagonal) damping.
All Jacobians below are of the PREDICTION (J = -d residual / d state), so the step is
delta = (J^T J)^-1 J^T r  and it is ADDED to the state.
"""
from dataclasses import dataclass, field
import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
from .camera import distort

_HV = 1e-3          # s, step of the forward difference for d prior / dL
_GROSS_PX = 500.0   # px, median image residual above which a camera's start pose is re-initialised by resection


@dataclass
class BAResult:
    L: float
    sigma_L: float
    corr_L_cx: float
    corr_L_cy: float
    intr: np.ndarray
    R: np.ndarray
    C: np.ndarray
    X: np.ndarray
    sigma0: float
    n_obs: int
    n_points: int
    iterations: int
    history: list = field(default_factory=list)
    diag: dict = field(default_factory=dict)      # smallest eigenvalues of the scaled reduced system, L's null-space projection
    stop_reason: str = ''                         # 'converged' | 'step_search_failed' | 'max_iter'
    grad_norm: float = float('nan')               # Jacobi-scaled norm of the reduced (camera) gradient at the final state


def _skew(v):
    z = np.zeros(len(v))
    return np.stack([np.stack([z, -v[:, 2], v[:, 1]], -1), np.stack([v[:, 2], z, -v[:, 0]], -1),
                     np.stack([-v[:, 1], v[:, 0], z], -1)], -2)


def _expm(v):
    """Rodrigues, (n,3) rotation vectors -> (n,3,3)."""
    th = np.linalg.norm(v, axis=1)[:, None, None]
    K = _skew(v / np.maximum(th[:, :, 0], 1e-300))
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def _project_jac(Xc, k):
    """Pixels (n,2), d pixel / d Xc (n,2,3) and d pixel / d k (n,2,8), all analytic."""
    z = Xc[:, 2]; x, y = Xc[:, 0] / z, Xc[:, 1] / z
    f = k[0]; k1, k2, k3, t1, t2 = k[3:8]
    r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3; drad = k1 + 2 * k2 * r2 + 3 * k3 * r2 ** 2
    xd, yd = distort(x, y, k)
    D = np.empty((len(z), 2, 2))
    D[:, 0, 0] = rad + 2 * x * x * drad + 2 * t1 * y + 6 * t2 * x
    D[:, 0, 1] = 2 * x * y * drad + 2 * t1 * x + 2 * t2 * y
    D[:, 1, 0] = 2 * x * y * drad + 2 * t1 * x + 2 * t2 * y
    D[:, 1, 1] = rad + 2 * y * y * drad + 6 * t1 * y + 2 * t2 * x
    Jn = np.zeros((len(z), 2, 3)); Jn[:, 0, 0] = 1 / z; Jn[:, 1, 1] = 1 / z; Jn[:, 0, 2] = -x / z; Jn[:, 1, 2] = -y / z
    Jxc = f * (D @ Jn)
    Jk = np.zeros((len(z), 2, 8))
    Jk[:, 0, 0], Jk[:, 1, 0] = xd, yd
    Jk[:, 0, 1] = 1.0; Jk[:, 1, 2] = 1.0
    for a, p in zip((3, 4, 5), (r2, r2 ** 2, r2 ** 3)):
        Jk[:, 0, a], Jk[:, 1, a] = f * x * p, f * y * p
    Jk[:, 0, 6], Jk[:, 1, 6] = f * 2 * x * y, f * (r2 + 2 * y * y)
    Jk[:, 0, 7], Jk[:, 1, 7] = f * (r2 + 2 * x * x), f * 2 * x * y
    uv = np.column_stack([k[1] + f * xd, k[2] + f * yd])
    return uv, Jxc, Jk


def _points_index(tp):
    if tp.points_index is None:
        tp.points_index = np.unique(tp.pid, return_inverse=True)[1]
    return tp.points_index


def _residuals(tp, R, C, k, X, L, t_photo, track, offset, sig):
    Xc = np.einsum('nij,nj->ni', R[tp.img], X[_points_index(tp)] - C[tp.img])
    uv, Jxc, Jk = _project_jac(Xc, k)
    r_img = tp.uv - uv
    r_c = (track.centres(t_photo + L) - offset - C) / sig
    return Xc, r_img, r_c, Jxc, Jk


def _residual_vector(tp, R, C, k, X, L, t_photo, track, offset, sig):
    """Unweighted stacked residual [image (2 nobs), prior (3 m)] -- used by the Jacobian test."""
    _, r_img, r_c, _, _ = _residuals(tp, R, C, k, X, L, t_photo, track, offset, sig)
    return np.concatenate([r_img.ravel(), r_c.ravel()])


def _retract(R, C, k, X, L, dc, dp):
    m = len(R); th = dc[:6 * m].reshape(m, 6)
    return (_expm(th[:, :3]) @ R, C + th[:, 3:], k + dc[6 * m:6 * m + 8], X + dp.reshape(-1, 3), L + dc[6 * m + 8])


def _huber_w(r, kh):
    """IRLS weight of a Huber loss on the norm of each row of r (threshold kh; kh = inf -> least squares)."""
    a = np.linalg.norm(r, axis=1); return np.where(a <= kh, 1.0, kh / np.maximum(a, 1e-300))


def _huber_rho(r, kh):
    a = np.linalg.norm(r, axis=1)
    with np.errstate(over='ignore', invalid='ignore'):          # rejected trial steps can produce absurd residuals
        return np.where(a <= kh, 0.5 * a * a, kh * a - 0.5 * kh * kh)


def _cost(r_img, r_c, hub):
    return float(_huber_rho(r_img, hub[0]).sum() + _huber_rho(r_c, hub[1]).sum())


def _linearise(tp, R, C, k, X, L, t_photo, track, offset, sig, hub):
    """Weighted Jacobians of the prediction and weighted residuals at the current state.
    Jc: (2 nobs + 3 m, nc) camera/global block (image rows then prior rows); Jp: (2 nobs + 3 m, 3 npnt)."""
    m, npnt, nobs = len(R), len(X), len(tp.pid); nc = 6 * m + 9; iL = nc - 1
    Xc, r_img, r_c, Jxc, Jk = _residuals(tp, R, C, k, X, L, t_photo, track, offset, sig)
    w = _huber_w(r_img, hub[0]); sw = np.sqrt(w)[:, None, None]
    swc = np.sqrt(_huber_w(r_c, hub[1]))[:, None]                                    # (m,1) prior weights
    Rn = R[tp.img]
    J_th = Jxc @ (-_skew(Xc))                    # exp([dth]x) Xc ~ Xc + dth x Xc = Xc - [Xc]x dth
    J_C = Jxc @ (-Rn); J_X = Jxc @ Rn
    rows = 2 * nobs
    cam_cols = (6 * tp.img)[:, None] + np.arange(6)
    cols = np.concatenate([np.repeat(cam_cols[:, None, :], 2, 1), np.broadcast_to(6 * m + np.arange(8), (nobs, 2, 8))], 2)
    vals = np.concatenate([J_th, J_C, Jk], 2) * sw                                     # (nobs,2,14)
    ri = np.repeat(np.arange(rows), 14)
    # prior rows: pred = (C - prior(L))/sig  ->  d/dC = +1/sig, d/dL = -v/sig
    # d prior / dL by a FORWARD difference of track.centres: a central difference (track.velocity) straddles a
    # discontinuity of the track (e.g. a strip start exactly at t_photo + L) and returns km/s velocities there.
    v = (track.centres(t_photo + L + _HV) - track.centres(t_photo + L)) / _HV
    pr = rows + np.arange(3 * m)
    pc = ((6 * np.arange(m))[:, None] + 3 + np.arange(3)).ravel()
    Jc = sp.csr_matrix((np.concatenate([vals.ravel(), (swc / sig).ravel(), (-v * swc / sig).ravel()]),
                        (np.concatenate([ri, pr, pr]), np.concatenate([cols.ravel(), pc, np.full(3 * m, iL)]))),
                       shape=(rows + 3 * m, nc))
    pidx = _points_index(tp)
    pcols = np.repeat((3 * pidx)[:, None] + np.arange(3), 2, 0)                        # (rows,3)
    Jp = sp.csr_matrix(((J_X * sw).reshape(rows, 3).ravel(), (np.repeat(np.arange(rows), 3), pcols.ravel())),
                       shape=(rows + 3 * m, 3 * npnt))
    r = np.concatenate([(r_img * sw[:, :, 0]).ravel(), (r_c * swc).ravel()])
    # point blocks V_p = sum_j J_X^T w J_X
    JXw = J_X * sw
    Vb = np.zeros((npnt, 3, 3)); np.add.at(Vb, pidx, np.einsum('nai,naj->nij', JXw, JXw))
    return dict(Jc=Jc, Jp=Jp, r=r, Vb=Vb, cost=_cost(r_img, r_c, hub))


def _block_diag(B):
    n = len(B); i = np.repeat(np.arange(n), 9) * 3 + np.tile(np.repeat(np.arange(3), 3), n)
    j = np.repeat(np.arange(n), 9) * 3 + np.tile(np.tile(np.arange(3), 3), n)
    return sp.csr_matrix((B.ravel(), (i, j)), shape=(3 * n, 3 * n))


def _normal(lin):
    Jc, Jp, r = lin['Jc'], lin['Jp'], lin['r']
    return dict(Hcc=(Jc.T @ Jc).toarray(), W=(Jc.T @ Jp).tocsr(), gc=Jc.T @ r, gp=Jp.T @ r, Vb=lin['Vb'])


def _fix_intr(ne, m, idx):
    """Hold the listed intrinsics (0 f, 1 cx, 2 cy, 3-5 k1-k3, 6-7 t1-t2) at their current values: a stiff diagonal
    weight on their reduced-system entries (their step and their covariance go to ~0)."""
    for i in idx:
        j = 6 * m + int(i); ne['Hcc'][j, j] += 1e12 * max(ne['Hcc'][j, j], 1.0); ne['gc'][j] = 0.0
    return ne


def _schur(ne, lam):
    """Damped reduced system S dc = rhs (Marquardt: diag *= 1 + lam on BOTH Hcc and the point blocks)."""
    Hcc = ne['Hcc'].copy(); Hcc[np.diag_indices_from(Hcc)] *= (1 + lam)
    Vb = ne['Vb']; Vl = Vb * (1 + lam * np.eye(3)) + 1e-12 * np.trace(Vb, axis1=1, axis2=2)[:, None, None] * np.eye(3)
    Vi = _block_diag(np.linalg.inv(Vl))
    WVi = ne['W'] @ Vi
    S = Hcc - (WVi @ ne['W'].T).toarray()
    return S, ne['gc'] - WVi @ ne['gp'], Vi


def _solve_spd(S, b):
    d = np.sqrt(np.maximum(np.diag(S), 1e-300))                     # Jacobi scaling (f in px vs k1 ~ 1e-2 ...)
    Ss = S / d[:, None] / d[None, :]
    return sla.cho_solve(sla.cho_factor(Ss), b / d) / d


def _resect(xn, yn, X, thr, n_trials=300, seed=0):
    """RANSAC (6-point DLT) space resection in normalised image coordinates -> (R, C) or None.
    Robustness is needed: undistortion returns the principal branch only, so observations of points far outside
    the field of view that the distortion polynomial folds back into the frame are outliers here."""
    def err(sol):
        xc = (X - sol[1]) @ sol[0].T
        with np.errstate(all='ignore'):
            e = np.hypot(xc[:, 0] / xc[:, 2] - xn, xc[:, 1] / xc[:, 2] - yn)
        return np.where(xc[:, 2] > 0, e, np.inf)
    rng = np.random.default_rng(seed); best, best_n = None, 0
    for _ in range(n_trials):
        j = rng.choice(len(X), 6, replace=False); sol = _dlt(xn[j], yn[j], X[j])
        if sol is not None:
            n = int((err(sol) < thr).sum())
            if n > best_n:
                best, best_n = sol, n
    if best is None:
        return None
    inl = err(best) < thr
    return _dlt(xn[inl], yn[inl], X[inl]) if inl.sum() >= 6 else best


def _dlt(xn, yn, X):
    """Linear (DLT) space resection in normalised image coordinates -> R (3,3), C (3,), or None."""
    mu = X.mean(0); s = np.sqrt(((X - mu) ** 2).sum(1).mean() / 3); Xh = (X - mu) / s
    Z = np.zeros((len(X), 4)); Xh1 = np.column_stack([Xh, np.ones(len(X))])
    A = np.vstack([np.hstack([Xh1, Z, -xn[:, None] * Xh1]), np.hstack([Z, Xh1, -yn[:, None] * Xh1])])
    P = np.linalg.svd(A)[2][-1].reshape(3, 4)
    T = np.diag([1 / s, 1 / s, 1 / s, 1.0]); T[:3, 3] = -mu / s; P = P @ T             # undo the point normalisation
    U, sv, Vt = np.linalg.svd(P[:, :3]); Rr = U @ Vt; sc = sv.mean()
    if np.linalg.det(Rr) < 0:
        Rr, sc = -Rr, -sc
    t = P[:, 3] / sc; Cc = -Rr.T @ t
    if np.median((X - Cc) @ Rr[2]) < 0:                                                   # points must be in front
        return None
    return Rr, Cc


def _reinit_gross_cameras(tp, R, C, k, X, gross_px, verbose=False):
    """Cameras whose median image residual exceeds gross_px (e.g. a C0 interpolated at a grossly wrong time)
    lie outside the basin of Gauss-Newton; re-initialise their pose by linear resection on the current points
    and keep it only if the median residual improves."""
    from .camera import undistort
    pidx = _points_index(tp)
    Xc = np.einsum('nij,nj->ni', R[tp.img], X[pidx] - C[tp.img])
    with np.errstate(all='ignore'):
        a = np.hypot(*(tp.uv - _project_jac(Xc, k)[0]).T)
    R, C = R.copy(), C.copy()
    o = np.argsort(tp.img, kind='stable'); bounds = np.searchsorted(tp.img[o], np.arange(len(R) + 1))
    for i in range(len(R)):
        s = o[bounds[i]:bounds[i + 1]]
        if len(s) < 6 or not np.median(a[s]) > gross_px:
            continue
        xn, yn = undistort((tp.uv[s, 0] - k[1]) / k[0], (tp.uv[s, 1] - k[2]) / k[0], k)
        sol = _resect(xn, yn, X[pidx[s]], thr=gross_px / 10 / k[0])
        if sol is None:
            continue
        xc = (X[pidx[s]] - sol[1]) @ sol[0].T
        anew = np.median(np.hypot(*(tp.uv[s] - _project_jac(xc, k)[0]).T))
        if verbose:
            print(f'camera {i}: median residual {np.median(a[s]):.3g} px -> {anew:.3g} px after resection '
                  f'(moved {np.linalg.norm(sol[1] - C[i]):.2f} m)')
        if anew < np.median(a[s]):
            R[i], C[i] = sol
    return R, C


def adjust(tp, R0, C0, k0, X0, t_photo, track, offset, L0, sigma_c=(0.02, 0.02, 0.03), huber_px=1.0, max_iter=30, verbose=False,
           huber_prior=3.0, fix_intr=()):
    m, npnt, nobs = len(R0), len(X0), len(tp.pid)
    R, C, k, X, L = R0.copy(), C0.copy(), np.asarray(k0, float).copy(), X0.copy(), float(L0)
    sig = np.asarray(sigma_c, float); offset = np.asarray(offset, float); t_photo = np.asarray(t_photo, float)
    nc = 6 * m + 9; iL = nc - 1; lam = 1e-3; hist = []; hub = (float(huber_px), float(huber_prior))
    args = (t_photo, track, offset, sig)
    R, C = _reinit_gross_cameras(tp, R, C, k, X, gross_px=_GROSS_PX, verbose=verbose)
    it = 0; stop = 'max_iter'
    for it in range(max_iter):
        lin = _linearise(tp, R, C, k, X, L, *args, hub); cost = lin['cost']; hist.append((cost, L))
        ne = _fix_intr(_normal(lin), m, fix_intr)
        accepted = False; new = cost; dc = np.zeros(nc)
        while lam <= 1e10:
            S, rhs, Vi = _schur(ne, lam)
            try:
                dc = _solve_spd(S, rhs)
            except (np.linalg.LinAlgError, ValueError):
                lam *= 10; continue
            dp = Vi @ (ne['gp'] - ne['W'].T @ dc)
            Rn, Cn, kn, Xn, Ln = _retract(R, C, k, X, L, dc, dp)
            _, ri_, rc_, _, _ = _residuals(tp, Rn, Cn, kn, Xn, Ln, *args)
            new = _cost(ri_, rc_, hub)
            if new < cost:
                R, C, k, X, L = Rn, Cn, kn, Xn, Ln; lam = max(lam / 10, 1e-9); accepted = True
                break
            lam *= 10
        if verbose:
            print(f'it {it}: cost {cost:.3f} -> {new:.3f}  L {L * 1e3:+.4f} ms  lam {lam:.0e}  dL {dc[iL] * 1e3:+.2e} ms')
        if not accepted:                                         # no damping gave a descent step: not a proof of convergence
            stop = 'step_search_failed'; break
        if (cost - new) < 1e-10 * cost:
            stop = 'converged'; break
        if abs(dc[iL]) < 1e-6 and (cost - new) < 1e-9 * cost:   # |dL| < 1 us and relative cost change < 1e-9
            stop = 'converged'; break
    # covariance of the camera/global block: undamped reduced system re-linearised at the final state
    lin = _linearise(tp, R, C, k, X, L, *args, hub); ne = _fix_intr(_normal(lin), m, fix_intr); cost = lin['cost']; hist.append((cost, L))
    S0, g_red, _ = _schur(ne, 0.0)
    gn = float(np.linalg.norm(g_red / np.sqrt(np.maximum(np.diag(S0), 1e-300))))
    n_held = len({int(i) for i in fix_intr})                 # held parameters (index 8 = L) are not estimated
    dof = max(2 * nobs + 3 * m - (nc - n_held) - 3 * npnt, 1); s0 = np.sqrt(2 * cost / dof)
    Sinv, estimable, diag = _covariance(S0)
    Sinv *= s0 ** 2; icx, icy = 6 * m + 1, 6 * m + 2
    if estimable[iL]:
        sL = np.sqrt(Sinv[iL, iL])
        cLx = Sinv[iL, icx] / (sL * np.sqrt(Sinv[icx, icx])) if estimable[icx] else np.nan
        cLy = Sinv[iL, icy] / (sL * np.sqrt(Sinv[icy, icy])) if estimable[icy] else np.nan
    else:                                          # L lies (partly) in an exact null space of the reduced system
        sL, cLx, cLy = np.inf, np.nan, np.nan
    return BAResult(L=L, sigma_L=float(sL), corr_L_cx=float(cLx), corr_L_cy=float(cLy), intr=k, R=R, C=C, X=X,
                    sigma0=float(s0), n_obs=nobs, n_points=npnt, iterations=it + 1, history=hist, diag=diag,
                    stop_reason=stop, grad_norm=gn)


_NULL_TOL = 1e-9    # relative eigenvalue (Jacobi-scaled reduced system) below which a direction is a null direction


def _covariance(S0):
    """Pseudo-inverse of the undamped reduced system plus a per-parameter estimability flag.

    The synthetic block (all cameras at one height, exactly nadir) has an exact f <-> point-depth (<-> k) null
    direction, and a single-direction block has the exact L <-> along-track block-translation null direction; a
    plain inverse turns either into round-off garbage (negative variances).  A parameter whose unit vector has a
    non-negligible component in the null space is not estimable (its variance is infinite); the marginal
    covariance of the estimable ones does not depend on how the null space is fixed, so the pseudo-inverse gives it.
    """
    d = np.sqrt(np.maximum(np.diag(S0), 1e-300)); Ss = S0 / d[:, None] / d[None, :]
    w, V = np.linalg.eigh(Ss)
    null = w < _NULL_TOL * w[-1]
    Vr = V[:, ~null]
    Sinv = (Vr / w[~null]) @ Vr.T / d[:, None] / d[None, :]
    estimable = np.sqrt((V[:, null] ** 2).sum(1)) < 1e-4
    idx = np.flatnonzero(~null)[:5]                      # smallest eigenvalues ABOVE the null threshold (near-degeneracy)
    diag = dict(eig_small=[float(x) for x in w[idx]], eig_max=float(w[-1]), n_null=int(null.sum()),
                L_null_proj=float(np.sqrt((V[-1, null] ** 2).sum())) if null.any() else 0.0,
                L_proj_smallest5=[float(abs(V[-1, i])) for i in idx])
    return Sinv, estimable, diag
