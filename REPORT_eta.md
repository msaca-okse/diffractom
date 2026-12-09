# Coarser eta bins (branch eta-coarsen, night 2026-12-08/09)

Martin (2026-12-08 evening): "work on this extensively during the night ... seeing how much we can coarsen the grid
with only minor sacrifices ... in the bulk odf fit in the al sample, I expect there is a lot to gain".

## What the branch adds (on origin/main 1f64dc8; not pushed, not merged)
- `EtaBinnedOperator(inner, f)` + `eta_binned_cfg(cfg, f)` (operators/eta_binning.py): the inner operator is built on
  f-times wider eta bins; forward = coarse prediction (mean over the wide bin) copied to its f fine bins, adjoint = sum
  of the f fine bins (exact transpose). Works around dense, local, windowed (flat data), subset-less (pf_mode dense)
  operators, inside SumOperator (accumulate) and under RayFactorOperator; batch products for SPDHG/PDHG on dense
  operators. Data, weights, losses, held-out stay on the fine bins.
- `reconstruct_odf(..., eta_binning=None | f | [f per level], eta_finish=0)`, `bulk_operator(..., eta_binning=f)`;
  eta-binned levels take L from main's `lipschitz_bound(op, iterations=2)`.
- Fix (also affects main): `RayFactorOperator.device_bytes()` counted a factors array shared by all phases once per
  phase: OSEM's memory plan (main 67c3cbc) saw 65 GB "used" and refused NWA slice 36 on 32 and 48 GB GPUs.
- Tests: tests/test_eta_binning.py (11). Full suite 334 passed (L40S). Default reconstruct_odf bitwise = origin/main.

RESULTS: see the tables in the notes (~/agent/notes/diffractom/perf-memory.md, 2026-12-09) and below.

## Al1050 bulk ODF (reconstruct_odf, 3 levels 4/2/1 deg; V100-SXM2, max_gb 7; scored by the TT fit after it:
SPDHG 30 at the basis size K, held-out Poisson deviance, lower = better)

| rotation k | eta f per level | ODF s | speed-up | held K 9210 | K 17443 | K 29464 |
|---|---|---|---|---|---|---|
| 1 | 1 (reference) | 1323 | 1.0 | 73.92 | 65.90 | 65.72 |
| 1 | 2 | 669 | 2.0 | 78.55 | 67.03 | 65.93 |
| 1 | 4 | 510 | 2.6 | 91.05 | 71.13 | 67.93 |
| 1 | 4,2,1 | 1001 | 1.3 | 75.91 | 66.08 | 65.63 |
| 2 | 1 | 578 | 2.3 | 77.46 | 66.33 | 65.42 |
| 3 | 1 | 400 | 3.3 | 82.08 | 67.08 | 65.45 |
| 2 | 2 | 244 | 5.4 | 81.69 | 67.40 | 65.83 |
| 3 | 2 | 149 | 8.9 | 86.61 | 68.46 | 66.03 |
| **2** | **2,2,1** | **460** | **2.9** | **74.22** | **65.78** | **65.67** |
| 3 | 2,2,1 | 271 | 4.9 | 81.39 | 67.04 | 65.50 |

- Coarse eta at the finest level costs held-out quality at small K (the selected basis changes); at the coarse levels it
  is free. Rotation binning (in main) is the bigger lever; the two combine.
- Recommendation: `rotation_binning=2, eta_binning=[2, 2, 1]`: 2.9x faster, same held-out at all K. For a large
  final K (29464) `rotation_binning=3, eta_binning=[2,2,1]` (4.9x) also holds.
- Part of the coarse-level gain is the PF mode: with eta f=2, `pf_mode="auto"` picks sparse at level 0 (14 s) instead
  of dense (111 s at k3).
- eta_finish (10 full-resolution FISTA iterations after an f=4 level) did not recover the loss: drop or leave unused.
- TT fit itself (sharp spots, SPDHG 30, K 17443): f2 77.75, f4 105.4 vs 65.90 -> never coarsen eta for Al spot fits.

## NWA 7034 slice 36 (OSEM, 18 phases; eta coarsened for the broad aggregates; held-out deviance)
Sweep, 6 epochs from the October start, A100: f1 213 s 13.3575 | f2 94 s 13.3604 (+0.02 %) | f3 64 s 13.3706 |
f4 53 s 13.3810 (+0.18 %) | f6 38 s 13.4123 | f8 33 s 13.4393 (+0.61 %).
Coarse first, then full resolution (deviance; mixed GPUs, so times from the sweep):
- +2 full epochs: from f1 13.3517, f4 13.3545, f8 13.3683.
- +4 full epochs: from f1 13.2684, from f2 13.2685, from f4 13.2708.
- 12 epochs at one resolution: f1 13.3075, f2 13.3106, f4 13.3331.
- So 6 epochs at f2 + 4 at f1 = 236 s vs 355 s for 10 at f1 (-33 %), same deviance; f4 start -45 %, +0.02 %.
- Aside: 6 + 4 epochs with a restart (13.268) beat 12 continuous epochs (13.308); the restart resets the OSEM state
  (subset order / start scaling). Worth a look separately.

## Proposal
1. Merge eta-coarsen (opt-in, defaults bitwise unchanged); separately the RayFactorOperator.device_bytes fix is a bug fix
   for main (OSEM memory plan) and could go first on its own.
2. Al pipeline: rotation_binning=2, eta_binning=[2,2,1] in the notebook/docs as the "fast" setting.
3. Rock fits: broad aggregates at f2-f4 for the early epochs, full resolution for the last ones.
