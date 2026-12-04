# Bragg-edge imaging

In time-of-flight neutron imaging every pulse lights the whole sample, and the arrival time of a neutron over the
known flight path gives its wavelength λ. Above λ = 2 d_hkl a family of lattice planes {hkl} can no longer diffract,
and the transmission of a powder rises there in a step: a Bragg edge. In a textured sample the edge heights change, and
in coarse-grained samples single crystals add dips between the edges, at wavelengths set by their orientation, so the spectrum of every
detector pixel carries information about the orientations along its line through the sample.

`BraggEdgeTomographicOperator` predicts the attenuation spectra −ln(T) of one slice from the same coefficients as
the diffraction operators: one image per orientation of the basis. The rotation axis is z, and each detector row
is one slice.

| Array | Shape |
|---|---|
| Coefficients | `(K, Ny, Nx)`, as for diffraction |
| Data: attenuation −ln(sample / open beam) | `(N_Omega, My, N_lam)`: rotation angles, detector pixels along the row, wavelengths |

```python
import numpy as np
from diffractom import (BraggEdgeTomographicOperator, FISTA, Huber, Material,
                        OrientationSet)

# neutron scattering sites: x, y, z, b_coh (fm), u^2 (Å^2);
# fcc 316L steel with an averaged b_coh
sites = [[0, 0, 0, 9.2, 0.0083], [0.5, 0.5, 0, 9.2, 0.0083],
         [0, 0.5, 0.5, 9.2, 0.0083], [0.5, 0, 0.5, 9.2, 0.0083]]
material = Material.from_neutron_sites(sites, a=3.596,
                                       space_group_number=225)

grid = OrientationSet.random_fundamental_zone(40000, "cubic",
                                              np.deg2rad(1.0), seed=0)
# about 3 degrees apart
grid = grid.prune(3.0)
# wavelengths (Å)
lam = np.linspace(1.5, 4.6, 220)
beam_angles = np.array([0, 30, 45, 60, 90, 120, 135, 150, 180])  # degrees

op = BraggEdgeTomographicOperator(
    material=material, grid=grid,
    beam_angles_deg=beam_angles, wavelengths_A=lam,
    e0=2e-3,                     # relative spread of the lattice spacings
    # detector pixels per row; image size in pixels
    My=128, Nx=128, Ny=128)

# attenuation: -ln(sample / open beam), (N_Omega, My, N_lam)
# (K, Ny, Nx)
x = FISTA(op, Huber(attenuation, 1.0)).run(200)
```

The GPU builds the matrix only with the RADEN pulse-tail model. For other instruments, pass their
`pulse_tail_fn` with `use_gpu=False` (NumPy, slower to build; the fit itself still runs on the GPU).

The main options:

| Option | What it sets |
|---|---|
| `e0` | rms relative spread Δd/d of the lattice spacings, a plain number (2e-3, not 2000 µε); it widens every edge |
| `pulse_tail_fn` | the pulse-tail length of the instrument as a function of λ; the default is RADEN (J-PARC) |
| `profile` | edge shape: `"legacy"` (default; the pulse tail only where the Gaussian width is small) or `"emg"` (exact convolution of the Gaussian with the exponential pulse tail) |
| `N_quad`, `sigma_distance` | average every basis function over `N_quad` orientations in a ball, for wide orientation spreads |
| `powder_xs`, `include_powder` | add a texture-free channel with a given powder attenuation spectrum |

Several phases: `bragg_edge_matrix` builds the matrix of one material without the operator. Stack the matrices of
all phases along the orientation axis and pass them to `MatrixTomographicOperator`.

The physics of the edge profiles and the beam geometry are in the docstring of
`diffractom.operators.bragg_edge_tomographic_operator`.

:::{placeholder} Worked example
:kind: tutorial

A reconstruction of measured RADEN data, with the data reduction from detector counts to attenuation spectra.
:::
