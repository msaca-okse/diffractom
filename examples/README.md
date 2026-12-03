# diffractom examples

Every example has its own folder with a notebook and the files it needs.

| Folder | Data | What it shows |
| --- | --- | --- |
| [`simulated/`](simulated/) | small simulated s3DXRD scan of aluminium (in the folder) | the basic pipeline: geometry, material, orientation grid, operator, Poisson reconstruction (SPDHG), IPF maps; tailored against uniform orientation grid |
| [`al1050_odf_basis/`](al1050_odf_basis/) | measured DanMAX (MAX IV) scan of an Al1050 slice (published by MAX IV; download and integrate first) | orientation basis from the bulk ODF (coarse-to-fine, no indexing), then Poisson texture tomography with SPDHG on that basis |

Install the packages the notebooks need with `pip install -e ".[examples]"` from the repository root.
