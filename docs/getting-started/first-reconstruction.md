# First reconstruction

A reconstruction consists of five steps:

1. Describe the scan geometry in a dictionary ({doc}`../user-guide/configuration`).
2. Set up the material, from lattice parameters (`Material.from_lattice_parameters`) or from a CIF file
   (`Material.from_cif`).
3. Build an orientation grid ({doc}`../user-guide/orientation-bases`).
4. Construct the forward operator.
5. Solve the inverse problem ({doc}`../user-guide/data-terms`).

The following runs on the example data from the repository root:

```python
import h5py
import numpy as np
from diffractom import Material, Grid, SinglePhaseForwardOperator, SPDHGPoisson

with h5py.File("examples/example_data.h5", "r") as f:
    data = f["data_array"][...].squeeze()     # (N_Omega, My, N_eta, N_rings)
    lattice = f["lattice"][...]               # direct lattice vectors (Å)
    hkl_list = f["hkl_list"][...]             # one reflection family per ring
    wavelength = float(f["wavelength"][...])  # Å
N_Omega, My, N_eta, N_rings = data.shape

# Scan geometry; directions in the sample frame at rotation angle 0
cfg = {
    "Nx": 99, "Ny": 99,                 # reconstruction grid (pixel size = translation step)
    "My": My,                           # translations
    "N_Omega": N_Omega,                 # rotation steps, the midpoints of equal steps over angle_range
    "angle_range": [0, 180],            # deg
    "cor_offset": 0,                    # centre-of-rotation offset (translation steps)
    "N_eta": N_eta,                     # azimuthal bins, the midpoints of equal bins over eta_angle_range
    "eta_angle_range": [0, 360],        # deg
    "energy": 12.398 / wavelength,      # keV
    "k_direction_0": [0, 0, 1],         # rotation axis
    "p_direction_0": [1, 0, 0],         # beam
    "detector_direction_origin": [0, -1, 0],       # eta = 0 on the detector
    "detector_direction_positive_90": [0, 0, -1],  # eta = 90 deg on the detector
}

# Material: lattice, wavelength and the diffraction rings in the data
mat = Material.from_lattice_parameters(
    lattice_matrix=lattice, symmetry_group="cubic",
    wavelength_A=wavelength, hkl_list=hkl_list,
)

# Orientation grid: Gaussian kernels of width sigma (radians) at random
# orientations in the fundamental zone, pruned to orientations 3 deg apart
grid = Grid.from_random_fundamental_zone(50000, "cubic", np.deg2rad(2.0))
grid.prune_close_orientations(theta_deg=3.0, target=15000)

# Forward operator; reserve_coefficient_arrays=0: the coefficients stay in host memory
op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, max_gb=0.5, normalized=True,
                                reserve_coefficient_arrays=0)

# NumPy arrays in and out: data (N_Omega, My, N_eta * N_rings), coefficients (K, Ny, Nx),
# coefficients[k] being the image of orientation k
b = data.reshape(N_Omega, My, N_eta * N_rings)
x = np.zeros(op.coeff_shape, dtype=np.float32)

# Poisson likelihood, minimised by stochastic primal-dual iterations over 8 subsets of the rotation
# angles; x is updated in place (streamed through the GPU). For measured data pass the counting gain
# (data units per detected photon, see "Data terms and solvers"); these simulated data need none.
solver = SPDHGPoisson(op, subsets=8)
x = solver.run(x, b, n_epochs=30, verbose=1, diagnostics_interval=10)
prediction = op.direct(x)  # (N_Omega, My, N_eta * N_rings)
```

{doc}`../user-guide/configuration` lists every key of `cfg`. Any key can also be passed as a keyword argument of
the operator, which overrides the dictionary.

The solvers constrain the reconstruction to the field of view by default (`support="fov"`: the pixels whose
centre projects onto the detector at every angle, i.e. the disk r <= My/2 - |cor_offset| for a full rotation).
This assumes that the sample stays in the beam during the scan. `support=None` disables the constraint, and an
`(Ny, Nx)` boolean array gives a custom support.

:::{media}
:light: first_result_light.webp
:dark: first_result_dark.webp
:alt: Two orientation maps of the simulated sample, coloured by orientation, and two images of one rotation step: the measured ring intensities and the prediction of the fit.
:width: 1920
:height: 660

Left and middle: for every voxel the orientation with the largest coefficient, coloured by the crystal direction along the rotation axis z
(perpendicular to the slice), for the script above (a uniform grid of K = 9 899 orientations with 2° kernels) and for the example notebook's tailored
grid (K = 543, 0.5° kernels); voxels with little intensity are blank. The tailored grid holds orientations close to those of the simulated grains, the
kind of prior knowledge that indexing gives ({doc}`../user-guide/orientation-bases`), so it is the best case. The example files have no ground-truth map;
the two maps show the same grains and differ by 2° (median) in orientation, about what a grid 3° apart allows. Right: one rotation step of the data
(ring 111; translations up, azimuth across) and both predictions, on the same square-root colour scale. The uniform grid's wide kernels blur the spots
and add weak ones that are not in the data; the tailored grid reproduces them. The white specks inside grains of the tailored map are voxels that the
unregularised fit leaves nearly empty; the total-variation option (`tv=`) removes most of them ({doc}`../user-guide/subsets`). Reconstructions of
simulated samples compared with their ground truth are in {doc}`../user-guide/orientation-bases` and the {doc}`../tutorials/index` gallery. The script
took 13 s on a V100 GPU, including building the operator.
:::
