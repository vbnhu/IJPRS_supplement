"""Read camera orientations and Brown intrinsics from a PIX4Dmapper export."""
import glob
import os

import numpy as np


def read_pix4d(run_dir):
    pre = glob.glob(os.path.join(run_dir, 'params', '*_pmatrix.txt'))[0][:-len('pmatrix.txt')]
    off = np.loadtxt(pre + 'offset.xyz')
    P, names = [], []
    for l in open(pre + 'pmatrix.txt'):
        q = l.split(); names.append(q[0]); P.append(np.array(q[1:13], float).reshape(3, 4))
    intr = {}
    for l in open(pre + 'pix4d_calibrated_internal_camera_parameters.cam'):
        q = l.split()
        if len(q) == 2 and q[0] in ('F', 'Px', 'Py', 'K1', 'K2', 'K3', 'T1', 'T2'):
            intr[q[0]] = float(q[1])
    ext = {}
    for l in open(pre + 'calibrated_external_camera_parameters.txt').read().splitlines()[1:]:
        q = l.split(); ext[q[0]] = np.array(q[1:4], float)
    return dict(offset=off, names=names, P=np.array(P), intr_mm=intr, ext=ext, prefix=pre)

class FixedCentres:
    """Per-image GNSS priors in the local object frame, in metres, with timing held fixed."""
    def __init__(self, centres):
        self.positions = centres

    def centres(self, times):
        return self.positions


def geotags(project, tag):
    """Read image name and east, north and up coordinates in metres."""
    files = list(project.glob(f"{tag}_*_geotags.txt"))
    if len(files) != 1:
        raise ValueError(f"Expected one {tag} geotag file in {project}, found {len(files)}.")
    positions = {}
    for line in files[0].read_text(encoding="utf-8-sig").splitlines():
        fields = line.split(",")
        if len(fields) >= 4:
            try:
                positions[fields[0].strip()] = np.array(fields[1:4], dtype=float)
            except ValueError:
                continue
    return positions
