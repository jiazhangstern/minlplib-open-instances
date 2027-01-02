# Changelog

## 2 January 2027

Still 340 of 522 instances closed. Better solution for an instance that stays open:

- `mpbp_34` (maximisation): solution 4963.350052 (before 4960.993950); gap 1.9 % with the bound 5060 (before 2.0 %).

## 1 January 2027

Latest update of the day: still 340 of 522 instances closed. Better solution for an instance that stays open:

- `mpbp_34` (maximisation): solution 4960.993950 (before 4907.800543; 4949.654376 earlier the same day); gap 2.0 % with the bound 5060 (before 3.1 %).

Earlier the same day: **340 of 522 instances closed (before 339).** No earlier proof known to us for the new one.

- `mpbp_21` (maximisation): 12522.939962, upper bound 12524.181 (before 12571), relative gap 9.91e-5 (`proofs/first/mpbp_21/`). Evidence class S (solver). One search tree for every number of transfers, the whole proof done twice with different random seeds; states of both passes and two independent coverage checks included.

Earlier the same day:

Still 339 of 522 instances closed. Better solution for an instance that stays open:

- `mpbp_21` (maximisation): solution 12522.939962 (before 12501.378572; 12514.196288, 12516.608313 and 12519.623288 earlier the same day); gap 0.38 % with the bound 12571.

Two corrections of the text, no result changes: the report and the README now say that 15 of the 18 closed `mpbp` instances rest on SCIP; `mpbp_05`, `mpbp_30` and `mpbp_33` are closed with linear mixed-integer relaxations solved by HiGHS.

## 31 December 2026

Latest update of the day: still 339 of 522 instances closed. Better solution for an instance that stays open:

- `mpbp_21` (maximisation): solution 12501.378572 (before 12445.262998); gap 0.56 % with the bound 12571.

Earlier the same day: **339 of 522 instances closed (before 338).** No earlier proof known to us for the new one.

- `mpbp_30` (maximisation): 8229.903663, upper bound 8230.711 (before 8290), relative gap 9.81e-5 (`proofs/first/mpbp_30/`). Evidence class S (solver). One search tree for every number of transfers, the whole proof done twice with different random seeds; states of both passes and two independent coverage checks included.

First updates of the day:

Still 338 of 522 instances closed. Better solution for an instance that stays open:

- `mpbp_30` (maximisation): solution 8229.903663 (before 8221.975947; 8223.508410 earlier the same day); gap 0.73 % with the bound 8290.

## 30 December 2026

Still 338 of 522 instances closed. Better results for instances that stay open:

- `pooling_sppc3pq`, `pooling_sppc3stp`, `pooling_sppc3tp`: lower bound -130140 (before -130315.02, listed in the library and published by Dey and Gupte); best solution -128022.2702, relative gap 1.65 % (before 1.79 %) (`proofs/first/pooling_sppc3/`).
- `pooling_sppc1pq`, `pooling_sppc1stp`, `pooling_sppc1tp`: lower bound -112200 (before -117066.38, the best one listed in the library for the three versions); best solution -104095.8354, relative gap 7.79 % (before 12.46 %). Same method as for `pooling_sppc0` (`proofs/first/pooling_sppc1/`).

## 29 December 2026

Still 338 of 522 instances closed. Better results for instances that stay open:

- `mpbp_30` (maximisation): solution 8221.975947 (before 8216.606975); gap 0.83 % with the bound 8290.
- `pooling_sppb0pq`, `pooling_sppb0stp`, `pooling_sppb0tp`: lower bound -44000.1000 (before -44564.92, the best one listed in the library for the three versions); best solution -43412.4119, relative gap 1.35 % (before 2.65 %). All 552,509 end nodes of the search tree certified, in two full runs on two computers (`proofs/first/pooling_sppb0/`).
- `pooling_sppc0pq`, `pooling_sppc0stp`, `pooling_sppc0tp`: lower bound -91700 (best published bounds found: -93325.22 in the notes of Gusev and Bernal Neira, -95124.69 in the library); best solution -88125.0940, relative gap 4.06 % (before 5.9 % with the published bound). New here: cuts over all quality rows of a terminal at once, each proved from its multipliers (`proofs/first/pooling_sppc0/`).
- `pooling_sppb2pq`, `pooling_sppb2stp`, `pooling_sppb2tp`: lower bound -55250.0881 (before -55892.80, the best one listed in the library for the three versions); best solution -54652.9726, relative gap 1.1 % (before 2.3 %). All 351,386 end nodes of the search tree certified, in two full runs on two computers (`proofs/first/pooling_sppb2/`).
- `proofs/first/pooling_sppa5/`: six modules added that `prep.py` needs (it prepares the search); the check of the proof did not need them.

## 28 December 2026

**Second update of the day: 338 of 522 instances closed (before 334).** No earlier proof known to us for the new ones.

- `gabriel10` (maximisation): 238.355914, upper bound 238.37971, relative gap 9.98e-5 (`proofs/first/gabriel10/core/`). Evidence class S (solver). This is a new computation after the withdrawal described below: every cut was checked with a separate program, and random feasible plans were tested against all rows.
- `pooling_sppa5pq`, `pooling_sppa5stp`, `pooling_sppa5tp`: -27922.0748, lower bound -27924.8001, relative gap 9.76e-5 (`proofs/first/pooling_sppa5/`). All 3,642,226 end nodes of the search tree certified, in two full runs on two computers.
- `gabriel09` (maximisation, stays open): upper bound 131.408624 (before 133.392056; `proofs/first/gabriel09/`), computed again with the corrected program and tested in the same way.
- `mpbp_33` (closed on 27 December): programs and logs of a further test added; no row of the relaxation is violated by about 3,000 feasible plans.

First update of the day:

**Correction.** Two upper bounds published on 27 December are withdrawn: 131.335227 for `gabriel09` and 238.62211 for `gabriel10`. The program that made the cuts for the first delivery of a tank kept only one of two coefficients when a flow counted twice, so some cuts removed feasible plans. Our repeats used the same program and could not show this. The bounds from before are valid again and do not use these cuts: 133.392056 for `gabriel09` and 238.818001 for `gabriel10`. The programs of the withdrawn bounds are removed (they are in the history of this repository). The solutions are correct. No closed instance is affected.

Still 334 of 522 instances closed. Better results for instances that stay open here:

- `gabriel10` (maximisation): solution 238.355914 (before 238.308362); gap 0.19 % with the valid bound.
- `ex8_3_8`: lower bound -3.4000012 (before -3.750383) (`proofs/first/ex8_3_8/`). The preprint of A. Alviz-Meza (version 1.3, 25 December 2026) reports a stronger bound, 3.25612 in absolute value, which would solve the instance.

## 27 December 2026

Still 334 of 522 instances closed. Better results for three instances that stay open:

- `densitymod`: lower bound 0.045 (before 0.04) (`proofs/first/densitymod/`).
- `kall_ellipsoids_tc05a`: lower bound 32.39 (before 31.9) (`proofs/first/kall_ellipsoids_tc05a/`). Its literature label changes from P to N, because both of our values are better than the published ones.
- `gabriel10` (maximisation): solution 238.308362 (before 238.22) (`proofs/first/gabriel10/`).

Earlier the same day: 334 of 522 instances closed.

New: `glider400` (distance at most 3920272.853 m, best solution 3919914.562 m, gap 9.14e-5; before only the library's bound of 10000250 m). No earlier proof known to us (`proofs/first/glider/`). The coverage check and the three slices next to the best step length were repeated on a second computer; the other six slices were computed once.

Better results for instances that stay open:

- `nuclear25`, `nuclear25a`, `nuclear25b`: lower bound -1.138 (before -1.145985987). `nuclear49`, `nuclear49a`, `nuclear49b`: -1.158800001 (before -1.159890798) (`proofs/first/nuclear_storage/`).
- `pooling_sppa5pq`, `pooling_sppa5stp`, `pooling_sppa5tp`: lower bound -28130.0355 (before -28155.48418, from the library) (`proofs/first/pooling_sppa5/`).
- `arki0002`: lower bound 0.8854484 (before 0.871429), solution 0.921105892 (before 0.951123001) (`proofs/first/arki0002/`).
- `gabriel09` (maximisation): upper bound 131.335227 (before 133.392056; WITHDRAWN on 28 December), solution 117.231948 (before 117.196948). `gabriel10` (maximisation): upper bound 238.62211 (before 238.818001; WITHDRAWN on 28 December). Both bounds come from a solver in floating-point arithmetic.
- `pooling_sppc0pq`, `pooling_sppc0stp`, `pooling_sppc0tp`: solution -88125.09396 (before -88124.63545).

Earlier the same day: 333 of 522 instances closed.

New, no earlier proof known to us:

- `pooling_sppb5pq`, `pooling_sppb5stp`, `pooling_sppb5tp` (three versions of one problem): lower bound -60693.9747, best solution -60687.90655, gap 9.99895e-5, so only just within our tolerance of 1e-4 (`proofs/first/pooling_sppb5/`). The check bounds all rounding errors.
- `dosemin3d`: lower bound 0.306225, best solution 0.306255, gap 9.80e-5 (`proofs/first/dosemin3d/`). A second program checked the cover, the tightest pieces and a sample of the others, not all pieces.
- `mpbp_33`: upper bound 7995.46, best solution 7994.6823, gap 9.73e-5 (`proofs/first/mpbp_33/`), by a solver in floating-point arithmetic, done twice with different random seeds.

Better solution for `pooling_sppb2pq`, `pooling_sppb2stp` and `pooling_sppb2tp`, which stay open: -54652.97263, before -54604.03503.

Better solutions for three packing instances, which stay open: `kall_circlespolygons_c1p5b` 3.767013 (before 3.769606), `kall_circlespolygons_c1p6a` 3.521334 (before 3.743965), `kall_ellipsoids_tc05a` 38.335347 (before 38.335576).

Earlier the same day: 328 of 522 instances closed.

New: `glider200` (distance at most 2421030.214 m, best solution 2420803.457 m, gap 9.37e-5; before only a solver bound of 3.4e11). No earlier proof known to us (`proofs/first/glider/`).

Better bounds for instances that stay open: `dosemin3d` (0.3, before 0; gap 2.1 %; `proofs/first/dosemin3d/`) and `waterund32` (621.08, before 618.9; D. Rybin's web article claims a smaller gap, see the entry of 26 December). Better solution for `gabriel10` (238.22, before 238.137062).

## 26 December 2026

327 of 522 instances closed.

**Correction.** A [web article by D. Rybin](https://rybindmitry.github.io/blogs/gpt-6-2-astra-is-superhuman-in-mathematical-optimization.html) of 23 November 2026 claims results for two open instances that we did not mention here. For `waterund32` it states a gap of 0.36 %, which would need a lower bound of about 636.4; ours is 618.9. The instance was listed with "no better value found" and now carries the label C (a better value is claimed, but we could not check it). `acopf_caseactivsg25k_qcqp` is reported there as optimal; it is open here with a gap of 0.68 %, and the claim is now named next to the better published bound of Bienstock and Villagra. The article prints percentages only, and we found no certificates or solution files. Of the instances it names, none is among those we list as closed with no earlier proof found (label N).

New in the table of improved open instances: `gabriel10` (maximisation; solution 238.137062, before 236.84; bound 238.818001, before 239.2849144; `proofs/first/gabriel10/`).

Better bounds for instances that stay open: `nuclear25`, `nuclear25a`, `nuclear25b` (-1.145985987, before -1.146289770) and `nuclear49`, `nuclear49a`, `nuclear49b` (-1.159890798, before -1.16404) (`proofs/first/nuclear_storage/`).

Earlier the same day, 327 closed.

New: `glider100` (distance at most 983935.892 m, best solution 983842.258 m, gap 9.52e-5; before no bound). No earlier proof known to us (`proofs/first/glider/`).

Better bounds for instances that stay open: `ex8_6_1` (-30.877643, before -38.136187), `ex8_6_2` (-33.53463, before -41.98365), `densitymod` (0.04, before 0.03) `super3t` (-0.843414; the library has -1) and, slightly, `powerflow2736spp` (1315342.4518, before 1315338.9968). Better solution for `pooling_sppb5` in all three versions (-60687.9065, before -60687.7574).

Earlier the same day, 326 closed.

New: `elec100` (lower bound 4447.9113, solution 4448.3506, gap 9.88e-5; before 4447.0863). The library page already lists a solver bound that closes it, so it is counted with the instances closed before in the library; the certificate here can be checked by anyone (`proofs/first/elec100/`).

Better solutions for instances that stay open: `mpbp_33` (7994.6823, before 7992.5514) and, in all three versions, `pooling_sppb5` (-60687.7574, before -60685.3076).

Earlier the same day, 325 closed.

New: `elec50` (lower bound 1055.0817, gap 9.54e-5; before 1054.6988). The library page already lists a LINDO bound equal to the best value, so it is counted with the instances closed before in the library; the certificate here can be checked by anyone (`proofs/first/elec50/`). Better bound of the same kind for `elec25` (243.742927, before 243.5733; gap 2.86e-4, stays open).

Earlier the same day, 324 closed.

**Correction.** `ex8_3_2`, `ex8_3_3`, `ex8_3_4`, `ex8_3_5` and `ex8_3_9` were listed here with no earlier proof found. A. Alviz-Meza had published proofs for them a few hours before this repository became public ([doi 10.5281/zenodo.25612325](https://doi.org/10.5281/zenodo.25612325), 24 December 2026; preprint, not peer reviewed, not checked by us). The five instances now carry the label S and cite the preprint. The same preprint is added as a source for `ex8_3_7` and, in version 1.3, for `ex8_3_8`, which stays open in this work. The author's name is corrected from "J. Alviz-Meza" to "A. Alviz-Meza" in the sources of other instances. The number of closed instances with no earlier proof or claimed solution known to us falls by five for this reason. Thanks to A. Alviz-Meza for pointing this out (issue 1).

New: `popdynm200` (lower bound 19744.5696, gap 9.93e-5; the library lists 0), proved in nine cases with ball arithmetic on two computers (`proofs/first/popdynm200/`), and `ex8_3_7` (gap 9.0e-5), solved before in the preprint named above, here with another proof (`proofs/first/ex8_3_7/`).

Better bounds for instances that stay open: `waterund32` (618.90, before 579.93), `space960` (7,555,000, before 6,945,000), `densitymod` (0.03, before 0), `topopt-mbb_60x40_50` (10.561257, library 10.199005), `topopt-cantilever_60x40_50` (9.127777, library 8.887800) and `mpbp_21` (12571, before 12603.68). Each has a folder in `proofs/first/`. Better solution for `pooling_sppc3` in all three versions (-128022.2702).

## 25 December 2026

322 of 522 instances closed. New: `popdynm100` (lower bound 19744.5686, gap 9.93e-5; the library lists 0), proved in nine cases with ball arithmetic on two computers (`proofs/first/popdynm100/`). Upper bound for `mpbp_33` (8040, before 8111.67, `proofs/first/mpbp_33/`). Better solutions for `mpbp_33` (7992.5514) and, in all three versions each, `pooling_sppc0` (-88124.6355) and `pooling_sppc3` (-128011.8597).

Earlier the same day, 321 closed: upper bound for `mpbp_30` (8290, before 8348.95, `proofs/first/mpbp_30/`); solutions for `pooling_sppc1` (-104095.8354) and `pooling_sppc3` (-127521.6027), all three versions of each. 321 of 522 are closed.

Earlier the same day: Better values for instances that stay open; 321 of 522 are closed. Lower bounds for `nuclear14`, `nuclear14a` and `nuclear14b` (-1.142600, `proofs/first/nuclear_storage/`) and `arki0002` (0.871429, before 0, `proofs/first/arki0002/`); upper bound for `mpbp_34` (5060, `proofs/first/mpbp_34/`); solutions for `pooling_sppb2` (-54604.0350) and `pooling_sppc0` (-88113.3483), all three versions of each.

Earlier the same day, 321 closed. New: `mpbp_05` (upper bound 7676.88, solution 7676.156, gap 9.4e-5), which had been solved before in the literature; every part of the proof was settled on two computers (`proofs/first/mpbp_05/`). Also `waterund01`, `waterund17` and `waterund18`, closed before in the library, now by one linear program each with a bound in exact rational arithmetic (`proofs/first/waterund01_17_18/`). `waterund01` had been left out on 24 December because two repeats with SCIP did not confirm it.

Earlier the same day, 317 of 522 instances closed. New: `elec200` (lower bound 18437.1394, solution 18438.8427, gap 9.2e-5; the exact bound published before left a gap of 1.3e-4). The bound is checked for all triples of points by two programs that share no code, in ordinary double precision (`proofs/first/elec200/`).

Better values for instances that stay open: proved lower bounds for `nuclear14`, `nuclear14a`, `nuclear14b` (-1.144597) and `nuclear25`, `nuclear25a`, `nuclear25b` (-1.146290), in `proofs/first/nuclear_storage/`; bounds and solutions for `mpbp_05`, `mpbp_21` and `mpbp_30`, in `proofs/first/mpbp_bounds/`; solutions for `mpbp_33` and for `pooling_sppb2`, `sppb5`, `sppc1` and `sppc3` (all three versions of each).

Earlier the same day, 316 closed. New: `popdynm50` (lower bound 19744.5853, gap 9.9e-5; the library lists 0), proved with ball arithmetic and confirmed by a second program (`proofs/first/popdynm50/`).

Earlier the same day, 315 closed. New: `mpbp_07` (solver claim, gap 4.5e-5; the published gap was 2.6e-4), with the logs of both runs in `proofs/second/mpbp_07/`.

## 24 December 2026

First public version: 314 of 522 instances closed.

Later the same day: the report was added (`report/`), the README explains the literature labels and names further weak points (`heatexch_gen1` to `gen3`, `ngone`, `kan`), and `wastepaper6` was rerun from a clean copy.

`waterund01` is not counted as closed: two repeats with loosened equations did not confirm the first run.

Not finished at the time of release: the search for `popdynm50`.
