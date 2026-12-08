"""Generate an ideal level, planar crosswind block and verify the +50 ms response."""
import numpy as np

from lctime.ba import adjust
from lctime.camera import project
from lctime.tiepoints import TiePoints
from lctime.data import FixedCentres


def main():
    height_m = 250.0
    ground_speed = 16.0
    wind_east = 4.0
    offset_s = 0.050
    intr = np.array([4000., 3000., 2000., 0., 0., 0., 0., 0.])
    rng = np.random.default_rng(42)
    ground = np.column_stack((rng.uniform(-90, 180, 400), rng.uniform(-80, 300, 400),
                              np.zeros(400)))
    rotations, centres, velocities = [], [], []
    pids, images, pixels = [], [], []
    for strip in range(4):
        direction = 1 if strip % 2 == 0 else -1
        forward = np.array([-wind_east, direction * ground_speed, 0.])
        forward /= np.linalg.norm(forward)
        rotation = np.array([[forward[1], -forward[0], 0.], -forward, [0., 0., -1.]])
        stations = np.linspace(0, 225, 6)[::direction]
        for north in stations:
            centre = np.array([strip * 35., north, height_m])
            uv = project((ground - centre) @ rotation.T, intr)
            visible = (uv[:, 0] > 0) & (uv[:, 0] < 6000) & (uv[:, 1] > 0) & (uv[:, 1] < 4000)
            pids.extend(np.flatnonzero(visible))
            images.extend([len(centres)] * int(visible.sum()))
            pixels.extend(uv[visible])
            rotations.append(rotation)
            centres.append(centre)
            velocities.append([0., direction * ground_speed, 0.])

    ids = np.asarray(pids)
    keep = np.bincount(ids)[ids] >= 3
    point_ids, point_index = np.unique(ids[keep], return_inverse=True)
    observations = TiePoints(ids[keep], np.asarray(images)[keep], np.asarray(pixels)[keep],
                             list(range(len(centres))), point_index)
    xyz = ground[point_ids]
    original = np.asarray(centres)
    shifted = original + np.asarray(velocities) * offset_s
    # Free all eight interior parameters. A constant track and index 8 fix the timing parameter.
    fit = adjust(observations, np.asarray(rotations), shifted, intr, xyz, np.zeros(len(centres)),
                 FixedCentres(shifted), np.zeros(3), L0=0., sigma_c=(0.006, 0.006, 0.009),
                 huber_px=np.inf, huber_prior=np.inf, fix_intr=(8,), max_iter=100)
    observed = np.r_[np.mean(fit.X - xyz, axis=0)[:2] * 100, fit.intr[2] - intr[2]]
    predicted = np.array([wind_east * offset_s * 100, 0.,
                          -intr[0] * np.hypot(ground_speed, wind_east) * offset_s / height_m])
    print(f"{len(centres)} images, {len(xyz)} tie points, {len(observations.pid)} image observations")
    print("                                    predicted     adjusted")
    for label, expected, measured in zip(("Mean east shift (cm)", "Mean north shift (cm)",
                                          "Principal point change y (px)"), predicted, observed):
        print(f"{label:32s} {expected:10.3f} {measured:12.3f}")
    print(f"Mean camera-prior shift (cm): {100 * (shifted - original).mean(axis=0)}")
    print(f"Stopping reason: {fit.stop_reason}")
    np.testing.assert_allclose(observed, predicted, atol=0.02, rtol=0)
    if fit.stop_reason != "converged":
        raise RuntimeError("The synthetic adjustment did not converge.")


if __name__ == "__main__":
    main()
