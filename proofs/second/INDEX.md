# Proof material for the 27 closed instances

**mpbp re-check finished, 24 December 2026: all 14 closures hold, each within the 1e-4 limit.** Reason for the re-check: a control run for mpbp_07 found that SCIP 10.0.2 can wrongly report "infeasible" on this model. One part that contains a verified point worth 3631.4849 was declared empty at the cutoff 3631.30, in 1 of 16 random seeds. So every part of all 14 instances was solved again with all nonlinear equations and quality limits widened by 1e-3 (1e-4 in five instances or parts where 1e-3 moves the optimum too much: mpbp_19, 31, 32, and the part with the best point in mpbp_09 and 22). This is a relaxation of the model, and true solutions no longer sit on the edge of SCIP's tolerance (1e-6). No answer of the earlier passes was contradicted. The bounds given are those of the re-check; the largest gap is 8.0e-5 (mpbp_32), all others are at most 4.5e-5. The evidence is still a solver claim, not an exact proof. Logs: `mpbp/runs/wide_NN/` and `mpbp/runs/wide_direct/`; checks: `mpbp/checks/cover_wide_NN.log`. The other 12 closed instances do not use this model.

**mpbp_07 closed, 25 December 2026 (solver claim, gap 4.5e-5).** Bound 3631.6483, point 3631.4849. The problem was split into 615 parts, and every part was solved twice with the widened equations (1e-3) and different random seeds. The part that contains the best point was not declared empty in either run. One part of the second run (585) reached its time limit with a bound that already gives a gap of 4.7e-5; it was repeated with the same seed and a longer limit. Published before with nearly the same values: Ovalle et al. 2026 (bound 3632.4167, point 3631.485, gap 2.6e-4).

Last change: 25 December 2026 (mpbp_07 added). Each folder holds the scripts with all helper modules, the certificate or partition, the check, the logs, the model files, the best points and a README with commands, expected output, run times, versions and the assumptions that are not proved. All paths are relative: run the commands from inside the family folder. Every check marked "passed" was run from a copy of these files.

"Evidence" says how strong the result is: **exact** (whole numbers or fractions), **theorem** (follows from a mathematical fact), **rigorous** (rounding errors are bounded), **numeric** (own program in ordinary floating point), **solver** (claim of SCIP at its tolerances).

| instance | folder | evidence | relative gap (mpbp: of the re-check) | what is there | check | missing or weak |
|---|---|---|---|---|---|---|
| faclay60 | `faclay60_70_75_80` | rigorous | 8.68e-05 | multipliers for 484,910 cuts, scripts, logs | passed | restart files (listed in the README) |
| faclay70 | same | rigorous | 8.88e-05 | multipliers for 325,164 cuts, scripts, logs | passed | log of the last `comb.py` run was not saved |
| faclay75 | same | rigorous | 9.43e-05 | multipliers for 411,534 cuts, scripts, logs | passed | logs of the last `comb.py` and `sbm.py` runs were not saved; restart file of 111.9 MB not copied |
| faclay80 | same | rigorous | 9.90e-05 | multipliers for 982,925 cuts, scripts, logs | passed | three restart files of 103.8 to 138.6 MB not copied |
| mpbp_03 | `mpbp` | solver | 0 | partition, logs of 3 passes (the last with full logs), split trees; re-check with widened equations | passed | |
| mpbp_04 | same | solver | 0 | logs with 3 seeds; re-check with widened equations | passed | target tests stopped at the time limit |
| mpbp_06 | same | solver | 0 | logs with 3 seeds, target tests; re-check with widened equations | passed | |
| mpbp_09 | same | solver | 4.2e-05 | partition, logs of 2 passes (the last with full logs); re-check with widened equations | passed | seed of 7 parts of the first pass not recorded |
| mpbp_15 | same | solver | 4.4e-05 | partition of 434 parts, logs of 1 pass, split tree; re-check with widened equations | passed | |
| mpbp_19 | same | solver | 1.4e-05 | logs with 3 seeds, target tests; re-check with widened equations | passed | |
| mpbp_22 | same | solver | 2.2e-05 | partition, logs of 3 passes (the last with full logs); re-check with widened equations | passed | |
| mpbp_31 | same | solver | 4.5e-05 | logs with 3 seeds, target tests; re-check with widened equations | passed | |
| mpbp_32 | same | solver | 8.0e-05 | logs with 3 finished seeds; re-check with widened equations | passed | one more seed stopped at its limit; one target test unfinished |
| mpbp_35 | same | solver | 4.5e-05 | partition, logs of 3 passes, reduced model; re-check with widened equations | passed | log of `phcheck.py` was not saved |
| mpbp_36 | same | solver | 2.4e-05 | partition of 341 parts, full logs of 1 pass, split tree, control runs; re-check with widened equations | passed | 66 parts of the re-check were repeated, see `mpbp/runs/modified_mpc/` |
| mpbp_46 | same | solver | 4.1e-05 | logs with 3 seeds; re-check with widened equations | passed | no target tests |
| mpbp_47 | same | solver | 4.2e-05 | partition, logs of 3 passes (the last with full logs); re-check with widened equations | passed | in the last pass one part stopped at its limit with bound 5114.6463 (gap 4.5e-07) |
| mpbp_48 | same | solver | 4.5e-05 | partition, logs of 3 passes (the last with full logs); re-check with widened equations | passed | |
| mpbp_07 | `mpbp_07` | solver | 4.5e-05 | partition of 615 parts, full logs of 2 passes with widened equations and different seeds, split tree | passed | one part of the second pass reached its time limit and was repeated with the same seed and a longer limit; both logs are there; the library's model file is not included |
| nuclearvb | `nuclearvb_vc_vd` | numeric, conditional | 7.8e-08 | enumeration programs, logs of 2 full runs | points passed; enumeration logs from the earlier runs | not proved that each pattern has exactly one equilibrium cycle; earlier public note proposes the same enumeration (see README) |
| nuclearvc | same | numeric, conditional | 4.7e-08 | same | same | same |
| nuclearvd | same | numeric, conditional | 5.9e-08 | same | same | same |
| ngone | `ngone` | rigorous | 1.75e-05 | certificate program, logs for 160 and 320 cells | passed | multipliers are computed again in each run, not stored |
| topopt-zhou-rozvany_75 | `topopt-zhou-rozvany_75` | numeric | 3.5e-07 | branch-and-bound programs, input data, logs of 2 complete runs | tests passed; tree logs from the earlier runs | search tree not stored; no interval arithmetic |
| chimera_selby-c16-01 | `chimera_selby-c16-01` | exact | 0 | split into 13 strips, multipliers, two independent solvers | passed | |
| junkturn | `junkturn` | exact | no feasible point | proof program | passed | |
| quantum | `quantum` | theorem | no minimum | programs, model file | passed | no .nl file exists for it, so the formula was copied by hand |

## Fresh passes with full logs

- **Without widening:** every stored partition except those of `mpbp_15` and `mpbp_36` was solved again from this package with new random seeds, and every problem solved in one piece with seed 101. Logs: `mpbp/runs/full_03/`, `full_09/`, `full_22/`, `full_35/`, `full_47/`, `full_48/` and `mpbp/runs/direct/` (04, 06, 19, 31, 32, 46).
- **With widened equations (the re-check of 24 December):** all 14 instances, including all 434 parts of `mpbp_15` and all 341 parts of `mpbp_36`. Logs: `mpbp/runs/wide_NN/` and `mpbp/runs/wide_direct/`.

These logs show version, seed, limits and tolerances in full.

## Not copied

Files over 100 MB: `sdp_80.npz` (138.6 MB), `sdp_75.npz` (111.9 MB), `sdp_80_bak2.npz` (107.7 MB), `sdp_80_bak.npz` (103.8 MB). They are restart files of the first-order method and are not needed for any check.
