# mpbp_03, 04, 06, 09, 15, 19, 22, 31, 32, 35, 36, 46, 47, 48

**mpbp re-check finished, 24 December 2026: all 14 closures hold, each within the 1e-4 limit.** Reason for the re-check: a control run for mpbp_07 found that SCIP 10.0.2 can wrongly report "infeasible" on this model. One part that contains a verified point worth 3631.4849 was declared empty at the cutoff 3631.30, in 1 of 16 random seeds. So every part of all 14 instances was solved again with all nonlinear equations and quality limits widened by 1e-3 (1e-4 in five instances or parts where 1e-3 moves the optimum too much: mpbp_19, 31, 32, and the part with the best point in mpbp_09 and 22). This is a relaxation of the model, and true solutions no longer sit on the edge of SCIP's tolerance (1e-6). No answer of the earlier passes was contradicted. The bounds given are those of the re-check; the largest gap is 8.0e-5 (mpbp_32), all others are at most 4.5e-5. The evidence is still a solver claim, not an exact proof. **Likely cause:** a public draft (SECQUOIA/agent-swarm-research, `minlp-notes/paper-open-minlplib/sections/08-solvers.tex`) explains such errors by SCIP relaxing the bounds of non-fixed variables only (`constraints/nonlinear/varboundrelax = r`), so that a rounding error on a fixed variable can cut off a true solution. In our case the false result disappears with the setting `b`, which relaxes fixed variables too. That is one part and one seed, so it does not prove the cause. The re-check used the widened equations instead and left this setting unchanged. Files on the false result: `runs/false_infeasible/`.

Multiperiod blending. The evidence is a **solver claim**: SCIP 10.0.2 on a reformulation, at its usual tolerances (feasibility 1e-6). It is not an exact proof.

| instance | best point | bound of the re-check | relative gap | widening | re-check | bound of the earlier passes | earlier passes |
|---|---|---|---|---|---|---|---|
| mpbp_03 | 2040.2681 | 2040.2681 | 0 | 1e-3 | 9 parts | 2040.2681 | 3 complete passes over a partition |
| mpbp_04 | 765.2972 | 765.2972 | 0 | 1e-3 | one piece | 765.2972 | solved in one piece, seeds 5, 17 and 101 |
| mpbp_06 | 337.1550 | 337.1550 | 0 | 1e-3 | one piece | 337.1550 | one piece, seeds 0, 7 and 101 |
| mpbp_09 | 3769.4850 | 3769.6416 | 4.2e-05 | 1e-3; 1e-4 for part 26 | 39 parts | 3769.4850 | 2 complete passes |
| mpbp_15 | 5333.8488 | 5334.0843 | 4.4e-05 | 1e-3 | 434 parts | 5333.8488 | 1 complete pass over 434 parts |
| mpbp_19 | 1203.2219 | 1203.2392 | 1.4e-05 | 1e-4 | one piece | 1203.2219 | one piece, seeds 0, 7 and 101 |
| mpbp_22 | 4368.7035 | 4368.7991 | 2.2e-05 | 1e-3; 1e-4 for part 5 | 10 parts | 4368.7035 | 3 complete passes |
| mpbp_31 | 1808.1191 | 1808.2005 | 4.5e-05 | 1e-4 | one piece | 1808.1191 | one piece, seeds 0, 7 and 101 |
| mpbp_32 | 1203.0280 | 1203.1246 | 8.0e-05 | 1e-4 | one piece | 1203.0280 | one piece, seeds 3, 41 and 101; seed 17 stopped at its limit with 1222.09 |
| mpbp_35 | 11696.1452 | 11696.6674 | 4.5e-05 | 1e-3 | 6 parts, reduced model | 11696.1453 | 3 complete passes, reduced model |
| mpbp_36 | -1738.7690 | -1738.7272 | 2.4e-05 | 1e-3 | 341 parts | -1738.7690 | 1 complete pass over 341 parts |
| mpbp_46 | 6000.9775 | 6001.2249 | 4.1e-05 | 1e-3 | one piece | 6000.9776 | one piece, seeds 3, 17 and 101 |
| mpbp_47 | 5114.6440 | 5114.8611 | 4.2e-05 | 1e-3 | 8 parts | 5114.6443 | 3 complete passes |
| mpbp_48 | 5175.8294 | 5176.0622 | 4.5e-05 | 1e-3 | 64 parts | 5175.8294 | 3 complete passes |

How to read the bounds:

- A part is "infeasible" when it holds nothing better than best - 0.00005 |best|. So a pass proves the best value up to a relative 5e-05, not to the last digit.
- In the re-check, SCIP also stopped a part as soon as its bound was within 4.5e-05 of the best point (status `duallimit`).
- The recorded bound is the largest of the best point, the bounds of the parts and, for the widened model, its slightly better optimum.

## Check the stored logs (seconds)

From this folder, for example:

    python work/cov.py 48 'runs/z48_*.log,runs/e48*.log' 'runs/s48_*.log,runs/e48*.log'
    python work/check_point.py mpbp_48

Each argument of `cov.py` is one complete pass. Expected: `uncovered []` and the bound of the table. The output for all instances is in `checks/cover_NN.log` and `checks/check_points.log`. For mpbp_35: `PHREC=-dry python work/phrec.py 35 'runs/h35_*.log' 'runs/k35_*_s2.log,runs/k35_36_36_s3.log'`.

| instance | logs of the passes | time limit per part, seeds |
|---|---|---|
| 03 | `G03_*`, `H03_*` | 500 or 1500 s; seeds 51 + part, 1051 + part |
| 09 | `y09_*`, `z09_*`, `z09b_*`, `z09c_*`, `e09*` | y: 400 s, seed not recorded; z: 1500 s, seed 1; z09b: 5400 s, seed 2; z09c: 3000 s, seed 1 |
| 22 | `z22_*`, `s22_*`, `e22*` | 1800 s, seed 1; 3000 s, seed 31 |
| 35 | `h35_*`, `k35_*` | 1500 s, seed 1; 270 to 900 s, seeds 2 and 3 |
| 47 | `p47_*`, `p47b_*`, `p47c_*`; `p47v_*` | 900 or 1800 s, seeds 11 and 12; 1800 s, seed 31 |
| 48 | `z48_*`, `s48_*`, `e48*` | 1500 s, seed 1; 3000 s, seed 31 |
| 36 | `B36_*` | 300, 700 or 2800 s, full logs with seed |
| 15 | `G15_*`, `z15*` | 700 to 1500 s, seed in the header of the newer logs |

These older logs hold the final line only (status, bound, nodes, options); the seeds come from my command history. The `e*` parts (more than 99 transfers) had 600 s and seed 1. The seed of the `y09` parts is not recorded.

### Logs of the re-check (widened equations)

    python work/cov.py 15 'runs/wide_15/part_*.log'          # also 03, 09, 22, 47, 48
    python work/covbox.py 36 'runs/wide_36/part_*.log'
    PHREC=-dry python work/phrec.py 35 'runs/wide_35/part_*.log'

Expected output: `checks/cover_wide_NN.log`. The six instances solved in one piece have one log each in `runs/wide_direct/`; its RESULT line is the result.

| instance | seed of part number i | time limit per part | solver time in total, one thread per part |
|---|---|---|---|
| 03, 47, 48 | 7001 + i | 7200 s | 0.7 h, 0.3 h, 8.2 h |
| 09 | 7001 + i; part 26: 7126 | 7200 s; part 26: 14400 s | 8.7 h |
| 22 | 7001 + i; part 5: 7101 | 7200 s | 0.4 h |
| 35 | 7001 + i | 3600 s | 0.3 h |
| 36 | 7001 + i | 7200 s | 36.2 h |
| 15 | even i: 7001 + i; odd i: 5001 + i | 7200 s | 64.8 h |
| one piece | 04, 06, 46: 7001; 19, 31, 32: 7002 | 14400 s | under 0.3 h together |

No part reached its time limit.

- **mpbp_15:** two sessions shared the parts. 333 parts ran with Python 3.12.14, the other 101 (odd) with Python 3.12.16, all with pyscipopt 6.3.0 and SCIP 10.0.2. Both sessions compared every log with the partition file and ran the coverage check, with the same result.
- **mpbp_36:** `covbox.py` counts 340 of the 341 parts. Part 230 asks for BE3 = -1 (minus one transfer), which no schedule can satisfy, so it is left out on purpose; parts 231, 232, 233 and 235 cover BE3 = 0, 1, 2 and 3 to 9999.
- **mpbp_36, repeated parts:** 66 parts first ran with a modified `mpc.py`. They were repeated with the packaged file, and only the repeats are in `runs/wide_36/`. All 66 agree with the first runs in status, bound, root bound, nodes and number of variables; see `runs/modified_mpc/`.

## Solve everything again

    python work/run_partition.py partitions/mpbp_48.json 8      # 8 parts at a time, then the coverage check
    sh work/run_all_partitions.sh python3 8                     # all six partitions
    python work/run_partition.py partitions/mpbp_36.json 8      # also mpbp_15; many hours
    sh work/run_direct.sh python3 04 06 19 31 32 46             # the six solved in one piece, without widening
    python work/mpc.py mpbp_32 14400 7002 np sh cum v par:propagating/obbt/freq=-1 par:separating/rlt/freq=-1 th=1e-4 dl=4.5e-5     # one of the six with widening (seeds and th in the tables above)

`run_partition.py` widens the equations as in the re-check; `--thin` switches this off. For the seeds of the re-check add `7001` after the number of parts at a time.

Total solver time of the earlier pass, one thread per part: 36: 16.5 h (341 parts), 15: 32.8 h (434 parts), 35: 21 min, 03: 31 min, 22: 35 min, 47: 55 min, 48: 3.3 h, 09: 3.8 h. Every new log starts with the version, seed, limits, tolerances and all changed parameters. See `runs/full_NN/` and `runs/direct/` for such logs, and INDEX.md for which of them are complete.

## Files

- `partitions/mpbp_NN.json`: the parts. T = number of transfers, S = fillings from supplies, D = deliveries, `S_s_t` = fillings from supply s in period t, T1 = transfers up to the last supply period, `BEk` = transfers between tanks up to period k, `D_d_t` = deliveries to customer d in period t, `SEk` / `DEk` = fillings / deliveries up to period k.
- `work/mpc.py`: lean model. `work/ph.py`: reduced model for mpbp_35. `work/mps.py`: first model, for the six solved in one piece. `mpb.py`, `mpm.py`, `mp.py`, `pol.py`, `record.py`: helpers. `work/grid.py`, `grid_b.py`: automatic splitting (03, 09, 15), with the trees `runs/tree*_NN.json`.
- `work/grid_box.py`: splitting into boxes of counts (36), with the tree `runs/treebox_36.json`; `work/dimtest.py` picks the counts to split on.
- `work/cov.py`, `work/covbox.py` (36), `work/phrec.py`, `work/parts.py`: coverage checks. Do not use the option `-r` here: it writes a result file.
- Tests: `work/mpfwd.py` (random points of the original model must be feasible in the reformulation, `runs/fwd_NN.log`), `work/mpctl.py` (targets just above and below the optimum, `runs/ctl_NN.log`), `work/phcheck.py` (full against reduced model).
- `work/mplns.py`, `mplns2.py`, `mph.py`: searches that found the points.

## Reasoning the bounds rest on (argued by hand, not machine-checked)

1. **Reformulation by source.** The flows are split by supply. The quality limits then become linear, and the only products left are share x flow.
2. **Earlier-transfer rule** (option `sh`; used for 03, 09, 15, 22, 36, 48). If a transfer from tank b in period t could take place in period t-1 at the same cost, some optimal plan does so. It can be moved unless b is being filled in t-1, the receiving tank discharges in t-1 or the same transfer is already used then, or the customer already gets something in t-1. The rule is only applied when costs, limits and capacities of the two periods are equal and the customer has no positive minimum in t. Moving a transfer lowers the sum of the periods, so the process ends.
3. **Counts.** S is at least the number of supply events, and D at least the number of positive customer minimums; `cov.py` uses this. A part with more fillings than supply events is split by the first event that is served twice or more. The hard parts of mpbp_15 are split further by the number of transfers between tanks up to the last supply period (every value belongs to exactly one part), and then by the first mandatory delivery that is served twice or more; `cov.py` checks that all cases are present. With one log hidden on purpose the check returned the weaker bound of the part above it (`checks/cover_15_negative_test.log`).
   mpbp_36 is split into boxes: every split replaces a part by parts that differ in one count and cover its whole range. `python work/covbox.py 36` checks this from the tree and takes each bound from the log whose options are exactly that box.
   Control for the rule and the counts: `runs/ctl_36_*.log`. The box with the counts of the stored point is empty under the rule, because two of its transfers can move from period 9 to 8 at the same cost (`work/canon.py`, `runs/canon36.txt`). The box with the shifted counts, and the original box without the rule, both return -1738.7690. Three boxes with impossible counts are empty.
4. **Late transfers.** Arcs into a tank from which no customer can be reached any more are left out; the program checks that they earn nothing.
5. **Reduced model (35).** After the last supply no tank changes its composition, so only the question which tank serves which later period remains.

Not proved: the correctness of SCIP's floating-point branch and bound. The widened equations guard against errors of the size of its tolerances, not against every error.

Target tests that did not finish: mpbp_04 (both) and mpbp_32 (above the optimum), see `runs/ctl_04.log` and `runs/ctl_32.log`. `runs/ck3_32_23.log` (seed 23) has no final result, because the run was stopped.

## Versions

Python 3.12.14, numpy 2.5.5, scipy 1.18.1, pyscipopt 6.3.0 (SCIP 10.0.2, SoPlex 8.0.2), highspy 1.16.1, clarabel 0.11.1, numba 0.68.1, casadi 3.8.2, mpmath 1.4.1, networkx 3.7, pandas 3.1.2; Apple clang 21.0.0; macOS 26 on an Apple M5 Pro (18 cores). Only open-source solvers.
