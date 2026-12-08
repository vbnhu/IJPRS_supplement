"""Generate an ideal level, planar crosswind block and verify the +50 ms response."""
import argparse

import numpy as np
from scipy.spatial.transform import Rotation

from lctime.ba import adjust
from lctime.camera import project
from lctime.tiepoints import TiePoints
from lctime.data import FixedCentres


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true",
                        help="Use terrain relief and compare four explicit GNSS prior weights.")
    args = parser.parse_args()
    height_m = 250.0
    ground_speed = 16.0
    wind_east = 4.0
    offset_s = 0.050
    intr = np.array([4000., 3000., 2000., 0., 0., 0., 0., 0.])
    rng = np.random.default_rng(42)
    ground = np.column_stack((rng.uniform(-90, 180, 400), rng.uniform(-80, 300, 400),
                              np.zeros(400)))
    if args.sweep:
        ground[:, 2] = 22 * np.sin(ground[:, 0] / 65) + 12 * np.cos(ground[:, 1] / 50)
    rotations, centres, velocities = [], [], []
    pids, images, pixels = [], [], []
    for strip in range(4):
        direction = 1 if strip % 2 == 0 else -1
        forward = np.array([-wind_east, direction * ground_speed, 0.])
        forward /= np.linalg.norm(forward)
        level = np.array([[forward[1], -forward[0], 0.], -forward, [0., 0., -1.]])
        stations = np.linspace(0, 225, 6)[::direction]
        for north in stations:
            centre = np.array([strip * 35., north, height_m])
            rotation = level
            if args.sweep:
                angles = [3 * np.sin(north / 65), 4 * np.cos(north / 75 + strip)]
                rotation = Rotation.from_euler("xy", angles, degrees=True).as_matrix() @ level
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
    rotations = np.asarray(rotations)
    predicted = np.array([wind_east * offset_s * 100, 0.,
                          -intr[0] * np.hypot(ground_speed, wind_east) * offset_s / height_m])
    print(f"{len(centres)} images, {len(xyz)} tie points, {len(observations.pid)} image observations")
    # Free all eight interior parameters. A constant track and index 8 fix the timing parameter.
    def solve(horizontal_cm):
        sigma = np.array([1.0, 1.0, 1.5]) * horizontal_cm / 100
        result = adjust(observations, rotations, shifted, intr, xyz, np.zeros(len(centres)),
                        FixedCentres(shifted), np.zeros(3), L0=0., sigma_c=sigma,
                        huber_px=np.inf, huber_prior=np.inf, fix_intr=(8,), max_iter=500)
        if result.stop_reason != "converged":
            raise RuntimeError(f"Adjustment at {horizontal_cm} cm stopped: {result.stop_reason}")
        return result

    if args.sweep:
        print("Prior SD H/V (cm)   Ground shift E/N (cm)   Principal y change (px)   Camera H RMS (cm)")
        for horizontal_cm in (0.6, 2., 6., 20.):
            fit = solve(horizontal_cm)
            east, north = np.mean(fit.X - xyz, axis=0)[:2] * 100
            prior_rms = 100 * np.sqrt(np.mean(np.sum((fit.C[:, :2] - shifted[:, :2]) ** 2, axis=1)))
            print(f"{horizontal_cm:6.1f}/{1.5 * horizontal_cm:<6.1f}    {east:8.3f} {north:8.3f}"
                  f"             {fit.intr[2] - intr[2]:9.3f}          {prior_rms:9.3f}")
        return

    fit = solve(0.6)
    observed = np.r_[np.mean(fit.X - xyz, axis=0)[:2] * 100, fit.intr[2] - intr[2]]
    print("                                    predicted     adjusted")
    for label, expected, measured in zip(("Mean east shift (cm)", "Mean north shift (cm)",
                                          "Principal point change y (px)"), predicted, observed):
        print(f"{label:32s} {expected:10.3f} {measured:12.3f}")
    print(f"Mean camera-prior shift (cm): {100 * (shifted - original).mean(axis=0)}")
    print(f"Stopping reason: {fit.stop_reason}")
    np.testing.assert_allclose(observed, predicted, atol=0.02, rtol=0)


if __name__ == "__main__":
    main()
