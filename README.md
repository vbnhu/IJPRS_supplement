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

## From Pix4D runs to Tables 3 and 5

The study processed each pair in PIX4Dmapper 4.10.1 with the same photographs and checkpoint image marks. The baseline used the original exposure times. For the shifted run, 50 ms was added to every time tag and the camera positions and initial attitudes were interpolated again on the same trajectory. All shifts below are **shifted minus baseline**. The geotag files are inputs to Pix4D. The files under each run’s `params/` directory are outputs of Pix4D processing. The field files are held separately from this code repository.

| Published result | Baseline → shifted | Origin of the numbers |
|---|---|---|
| Table 3, rows labelled **Pix4D**, Grid E–W | H2 → H5 (reference), H10 → H7 (20/30 cm priors), H11 → H8 (interior orientation held) | Paired commercial solutions. Checkpoint shifts come from differences of the estimated ground coordinates. Camera residuals summarize the along-track component. Reprojection change uses each run’s reported mean pixel error. |
| Table 3, rows labelled **Own BA**, free interior orientation | Grid E–W H2 → H5, Hills-1 A1 → A3 | Two Python adjustments of the same measured image observations, with original and shifted GNSS priors. The public weight-sweep command covers these eight rows. The held-interior-orientation Own BA row is a separate control. |
| Table 5, Grid E–W | H2 geometry, H2 and H5 geotags | A formal reliability calculation on synthetic image observations projected through the exported flight geometry. H5 supplies the displacement used to derive flight direction and speed. |

### Field files used by the Python scripts

| File in the project directory | Contents and use |
|---|---|
| `TAG_*_geotags.txt`, both tags | Image name and GNSS camera easting, northing and height in metres. Match by image name. Subtract the baseline block offset to express the priors in a common local frame. |
| `BASE_unz/params/*_pmatrix.txt`, `*_offset.xyz`, `*_pix4d_calibrated_internal_camera_parameters.cam` | Supply baseline projection matrices, local origin and eight Brown camera parameters. The shared importer also reads `*_calibrated_external_camera_parameters.txt`. |
| `BASE_unz/params/*_tp_bingo.txt` | Measured image coordinates of automatic tie points and marked checkpoints. The Table 3 driver converts centred millimetres to pixels using 9504 px per 35 mm and the image centre (4752, 3168) px. It selects the vertical-axis convention giving the smaller baseline median reprojection error. |
| `TAG_unz/params/*_measured_estimated_gcps_position.txt`, both tags | For Table 3 Own BA, the driver uses these files to identify eligible checkpoints marked in both runs. It triangulates their baseline image marks separately with each Python solution. |
| `H2_unz/params/*_result_point_uncertainties.csv` | Table 5 uses exported terrain points with vertical standard deviation `sz < 0.10 m`. Columns are `x,y,z,sx,sy,sz`. |

### Worked example from Table 3

Run the first Grid command above. At 2/3 cm horizontal/vertical prior SD and 1 px image SD, the H2 baseline contains 405 matched images and 6,063 automatic points with at least three image observations each. The driver triangulates these points, fits the baseline, then refits the same observations with the H5 priors. Both fits use a 1 px Huber cutoff on image residuals. Checkpoints enter only after adjustment. For the tie-point mean, the driver retains points whose paired 3-D displacement is below 5 m. [Calculation and JSON output fields](weight_sweep.py)

| Quantity | Calculation with the Grid results | Table 3 entry |
|---|---|---|
| Principal-point share, ρ | Adjusted change in image y, +19.497 px, divided by the Eq. (4) prediction, +20.29 px. The prediction uses the paired geotag displacements, baseline image orientations and 246 m reference height. | 0.96 |
| Checkpoint and tie-point shares, S | For each group, project its mean east/north shift onto the predicted shift **p** = (−1.34, −21.80) cm using 100 (**m** · **p**) / (**p** · **p**). Checkpoints give **m** = (−0.89, −17.51) cm and 80.3%. Tie points give (−1.21, −18.72) cm and 85.9%. | 80 (86)% |
| Horizontal camera residual | In each fit, take the square root of the mean squared horizontal distance from an adjusted centre to its own GNSS prior. | 4.0 → 7.1 cm |
| Reprojection residual | In each fit, take the median Euclidean image residual over the retained image observations. | 0.95 → 1.07 px |

### Worked example from Table 5

The reliability command samples 3,000 eligible H2 terrain points with random seed 1, projects them into the 405 cameras, and retains the 2,997 seen in at least three images. It linearizes the bundle with an image SD of 1 px, eight free interior parameters and fixed timing. For each image it projects the adjusted camera-centre covariance onto the along-track direction derived from H5 minus H2. At a horizontal prior SD of 0.6 cm, the median directional redundancy is 0.106. The formal minimal detectable bias is **4.129 × 0.6 / √0.106 = 7.61 cm**. Dividing by the median ground speed of 15.29 m/s gives **4.98 ms**, reported as **5.0 ms**. [Covariance and detection calculations](reliability.py)

## Numerical tests

```sh
python -m pip install pytest==9.1.1
python -m pytest -q
```

The six tests cover finite-difference Jacobians, recovery of a known timing offset, convergence from different starting offsets, long-latency observations and the single-direction degeneracy. NumPy 2.4.4 and SciPy 1.17.1 are pinned in [requirements.txt](requirements.txt).

Use GitHub’s **Cite this repository** entry for software attribution and include the Git commit used for an analysis. The code is distributed under the [MIT license](LICENSE).
