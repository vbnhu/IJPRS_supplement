# Weighted bundle adjustment for GNSS-assisted UAV photogrammetry

Companion code for Bálint Vanek’s manuscript *Time-tag errors in low-cost GNSS-assisted UAV photogrammetry: hidden wind-driven map shifts and per-image repair*. Section 3.3 describes the solver. The repository includes the measured-tie-point weight sweep used for the free-interior-orientation rows of Table 3, the synthetic-geometry reliability calculation for Table 5, and a small, self-contained crosswind example.

## Run the crosswind example

Use Python 3.13 in a virtual environment. From the repository root, run

```sh
python -m pip install -r requirements.txt
python crosswind.py
```

The example generates 24 images on four reciprocal strips above 400 ground points on a horizontal plane. The aircraft tracks north and south at 16 m/s in a 4 m/s eastward wind. Shifting the camera priors by +50 ms gives eastward and northward **mean camera displacements of zero**. The adjusted ground moves **20.000 cm east**, and the image principal point moves **−13.194 px** in y. The script checks both against the ideal-block prediction. Image y points aft in this example. A reversed mounting changes the sign of the principal-point response.

To see the effect of the observation weights, run `python crosswind.py --sweep`. This self-contained variant adds terrain relief and a few degrees of camera roll and pitch. It holds image observations at unit pixel weight, varies the horizontal/vertical GNSS standard deviations, and prints ground displacement, principal-point change and horizontal camera-prior RMS. For the same 50 ms timing error the eastward map shift is 17.35 cm with 0.6/0.9 cm priors and 2.44 cm with 20/30 cm priors. These values describe the generated scene.

## What the solver estimates

`lctime/ba.py` estimates a rotation and projection centre for each image, 3-D tie-point coordinates, and eight shared Brown interior-orientation parameters. Their order is focal length, principal point x and y (pixels), three radial coefficients and two tangential coefficients. Rotations are world-to-camera. Camera centres and object points use the same local metric frame. Image observations are in pixels. The solver eliminates object points with a Schur complement and applies Levenberg–Marquardt damping. It also supports a common timing offset on a supplied trajectory. The weight sweep fixes this parameter so that a known offset can be injected through the camera-centre priors.

For Table 3 the image Huber cutoff is 1 px, the camera priors use quadratic loss, and each prior has diagonal covariance. East and north have the same standard deviation. The driver divides the physical prior standard deviations by the image standard deviation to express relative weights in the solver’s unit-pixel convention. Checkpoints are withheld from both adjustments and triangulated afterwards. The map shifts are paired coordinate differences.

## Run the field calculations

The crosswind example and tests generate their own observations. The commands below require field-run exports supplied separately. They read plain text and run without a PIX4Dmapper installation.

```sh
python weight_sweep.py PATH_TO_GRID_EXPORTS grid --horizontal-cm 2 --output grid-2cm.json
python weight_sweep.py PATH_TO_GRID_EXPORTS grid --output grid-sweep.json
python weight_sweep.py PATH_TO_HILLS1_EXPORTS hills --output hills-sweep.json
python reliability.py PATH_TO_GRID_EXPORTS --output grid-reliability.json
```

| Calculation | Inputs and output |
|---|---|
| Grid weight sweep | H2 baseline and H5 shifted by +50 ms. Returns shifts, projected shares, camera residuals, image residuals and stopping reasons. |
| Hills-1 weight sweep | A1 baseline and A3 shifted by +50 ms. Uses the study’s 303 m reference height and checkpoint selection. |
| Grid reliability | H2 geometry and H2/H5 priors. Samples 3,000 candidate ground points with a fixed seed, projects them into the cameras, retains points with at least three views, and reports directional redundancy and minimal detectable biases for five prior settings. |

Each project directory contains one `TAG_*_geotags.txt` per tag. Its comma-separated rows begin with image filename, easting, northing and height in metres. A run directory is named `TAG_unz/params/`. The baseline needs the standard `*_pmatrix.txt`, `*_offset.xyz`, `*_calibrated_external_camera_parameters.txt` and `*_pix4d_calibrated_internal_camera_parameters.cam` exports. The weight sweep also reads baseline `*_tp_bingo.txt` observations and `*_measured_estimated_gcps_position.txt` from both runs. Reliability additionally reads baseline `*_result_point_uncertainties.csv`. The field importer uses the paper’s 9504 × 6336 image size and 35 mm sensor-width convention. For another camera, supply calibrated pixel coordinates or adapt the importer.

Two checks with the study’s original Grid inputs:

- Table 3, 2/3 cm horizontal/vertical priors and 1 px image SD: 405 images, 6,063 tie points, principal-point share 0.961, checkpoint share 80.3%, horizontal camera-residual RMS 4.0 cm before and 7.1 cm after injection.
- Table 5, 0.6/0.9 cm priors: median along-track redundancy 0.106, minimal detectable along-track bias 7.6 cm, equivalent to 5.0 ms at the block’s median speed.

## Numerical tests

```sh
python -m pip install pytest==9.1.1
python -m pytest -q
```

The six tests cover finite-difference Jacobians, recovery of a known timing offset, convergence from different starting offsets, long-latency observations and the single-direction degeneracy. NumPy 2.4.4 and SciPy 1.17.1 are pinned in [requirements.txt](requirements.txt).

Use GitHub’s **Cite this repository** entry for software attribution and include the Git commit used for an analysis. The code is distributed under the [MIT license](LICENSE).
