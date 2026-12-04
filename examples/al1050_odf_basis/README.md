# Al1050: orientation basis from the bulk ODF

Texture tomography of a slice through an Al1050 tensile specimen, measured by scanning 3DXRD at the DanMAX
beamline (MAX IV). The orientation basis is found from the data alone, without peak indexing: the bulk ODF of
the slice is reconstructed coarse to fine from the data summed over the translations, and its support becomes
the basis of the texture tomography (Poisson deviance, SPDHG). The notebook `al1050_odf_basis.ipynb` explains
every step. A second notebook, `al1050_refinement.ipynb`, refines the orientations and widths of that basis with
the differentiable forward model and checks the gain on rotation angles held out of the fit.

## Files

| File | Content |
| --- | --- |
| `al1050_odf_basis.ipynb` | the example: data, geometry, material, bulk ODF, basis, texture tomography, maps |
| `al1050_refinement.ipynb` | the basis refined (Gauss-Newton steps on orientations and widths), against a control, on held-out angles |
| `integrate.py` | azimuthal integration of all frames around 14 rings (pyFAI, polarization corrected) |
| `danmax.py` | reading the raw frames and motor positions of the 11 scan files (used by `integrate.py`) |
| `integrated_data.py` | reading the output of `integrate.py` (used by the notebook) |
| `LaB6_34p798keV_244p89mm.poni` | detector geometry (pyFAI), calibrated on LaB6 |
| `detector_mask.npz` | detector mask (`mask`: nonzero = masked; gaps, edges and bad pixels) |
| `al1050.par` | ImageD11 parameters: the aluminium unit cell (a = 4.054 Å, space group 225) and the detector geometry used for indexing |

## 1. Download the data

*Scanning 3DXRD dataset of tensile aluminum specimen*, MAX IV, PID
`20.500.14080/ff73157c-3675-46da-9bd4-bf91679551b3`:
https://scicat.maxiv.lu.se/datasets/20.500.14080%2Fff73157c-3675-46da-9bd4-bf91679551b3

Only the slice used here is needed: `raw/al1050_15pct_center_slice/scan-0048.h5` to `scan-0058.h5`.

## 2. Integrate

```bash
pip install pyFAI hdf5plugin
export DANMAX_AL1050_ROOT=/path/to/the/dataset   # the folder that holds raw/
python integrate.py /path/to/scan-0048-0058_integrated_polcorr
```

This writes `scan-0048-0058_integrated_polcorr.bin` (11 GB) and `.json` and takes about an hour on one GPU
with 16 worker processes.

## 3. Run the notebooks

Set `integrated_path` in the notebooks' first data cell to the output of step 2 and run `al1050_odf_basis.ipynb`,
then `al1050_refinement.ipynb` (it reads the basis the first one saves), from this folder. About 12 and 9 minutes
on a V100.
