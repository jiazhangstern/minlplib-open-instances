# Agentic Global Optimization: Global Optimality Certificates and Improved Bounds for Nonconvex Instances of MINLPLib

**This is an ongoing project that experiments with the capabilities of AI for global optimization.** The report is a progress report on the results obtained so far. This repository will be updated automatically as new results are obtained; changes are listed in [CHANGELOG.md](CHANGELOG.md).

Report, programs, certificates, logs and solutions for 522 nonconvex instances of [MINLPLib](https://www.minlplib.org) that the library's instance table does not mark as solved to a relative gap of 1e-4.

**Report:** [report/report.pdf](report/report.pdf). **All results in one table:** [results/instances.csv](results/instances.csv).

## Results, 26 December 2026

Baseline: the *best* bound of any solver on the live library pages of 22 December 2026, not the more cautious `dualbound` column of the instance table.

| | instances |
|---|---|
| attempted | 427 of 522 |
| closed (proved optimal within a relative gap of 1e-4, infeasible or unbounded) | 340 |
| of these, already closed by at least one solver in the library | 131 |
| of these, solved before only in the literature, as far as we found | 96 |
| of these, no earlier proof or claimed solution known to us | 113 |
| not closed, but best solution or bound known to us improved (for 3 of them there are outside claims of better values that we could not check, code C below) | 53 |

"No earlier proof known to us" means that a search for each instance found none. It is not a claim that none exists. Corrections are welcome: please open an issue.

## What a "closed" instance rests on

Every bound has an evidence class (column `evidence`):

- **E exact**: exhaustive enumeration, integer or rational arithmetic, or a known theorem.
- **V validated**: certified with rounding errors bounded (interval or rational arithmetic).
- **F floating point**: our own program or a dual bound evaluated in ordinary floating-point arithmetic.
- **S solver**: the claim of a solver (SCIP or HiGHS) at its tolerances, usually on a reformulated model.

Most bounds are of class F or S. They are computational results and not formal proofs, and they can be wrong. In every case the step from the library's model to the reduced problem has to be checked by a reader.

**Literature labels** (column `literature`; sources and links are in `solutions/claims.csv`)

| code | closed instances |
|---|---|
| N | no earlier proof found by us; this is not a claim of priority |
| R | a closely related problem was solved, for example with slightly different data or with a gap just above 1e-4 |
| U | unclear: an earlier claim exists, but without a bound that we could check |
| S | solved before: a publication or public solver log reports a proof or a gap of at most 1e-4 |
| L | the library page of an equivalent model shows a closing bound |
| empty | closed by at least one solver on its own library page |

| code | open instances: has a value better than ours been published? |
|---|---|
| N | none found; our improvement stands |
| P | yes, a better value is published |
| = | a published value or the page of an equivalent model equals ours |
| C | a better value is claimed, but we could not check it |
| S | a publication reports a solution of the instance |
| -- or empty | no improvement claimed; most of the empty ones are closed in the library (`powerflow2383wpr` is listed there as infeasible, so our bound for it adds nothing) |

**Known weak points**

- 15 of the 19 closed `mpbp` instances rest on SCIP 10.0.2, which returned a false "infeasible" on one part of `mpbp_07` that contains a verified point (`proofs/second/mpbp/runs/false_infeasible/`). Every part of the other 14 was therefore solved again with widened equations, without a failure. For `mpbp_15` (434 parts) the seeds are 5001 + index for odd parts and 7001 + index for even parts. For `mpbp_36` (341 parts), 66 parts first ran with a program copy that had one extra, unused option; they were repeated with the packaged program, with the same results (`proofs/second/mpbp/runs/modified_mpc/`). The false result disappears in our test case (one box, one seed) when SCIP also relaxes the bounds of fixed variables (`constraints/nonlinear/varboundrelax = b`); the repeats use loosened equations instead. The [SECQUOIA manuscript](https://github.com/SECQUOIA/agent-swarm-research) reports wrong results of SCIP 10 independently, on `waterno2` subproblems. `mpbp_07` itself was closed on 25 December 2026: each of its 615 parts was solved twice with widened equations and different seeds, and neither run declared the part with the best point empty (`proofs/second/mpbp_07/`). Ovalle, Bhatia, Laird and Grossmann ([2026](https://doi.org/10.1021/acs.iecr.5c02853)) had published nearly the same values, with a gap of 2.6e-4.
- Other closures that rest on SCIP for models with nonlinear equations were solved again in the same way (`proofs/first/rechecks/`). Confirmed: `ex1233`, `pooling_digabel16`, `waternd_blacksburg`, `kall_circlespolygons_c1p5a`, `multiplants_mtg1b`, `pindyck`, `gasprod_sarawak16` and `gasprod_sarawak81`. Not confirmed: `waterund01`, where two repeats stopped at gaps of 1.33e-4 and 1.35e-4. It is now closed without SCIP (`proofs/first/waterund01_17_18/`).
- `nuclearva`, `nuclearvb`, `nuclearvc`, `nuclearvd`, `nuclearve` and `nuclearvf` are closed by enumerating all loading patterns, in floating point and **under a condition that is not proved**: every pattern has exactly one equilibrium cycle in the whole region where the reactivities stay positive. The condition is needed for all patterns, also for those whose computed cycle violates the power limit or has a value below the target of the search, because a second, better cycle would otherwise not be excluded. It was tested on 20,000 random patterns per instance with 6 starts each; no second cycle was found. The test follows the fixed-point iteration, so it cannot find a cycle that repels the iteration. Without the condition the instances are open, and the best certified bounds we know of are those of the note named next, not ours.
  - *Credit.* The enumeration, its number of patterns and the condition were described before us in the public repository [SECQUOIA/agent-swarm-research](https://github.com/SECQUOIA/agent-swarm-research) (`minlp-notes/research-20260922/nuclear-global/assessment.md`, 23 September 2026), which estimated the cost and reports that a full run was started and stopped. The best points of `nuclearvb`, `nuclearvd` and `nuclearve` were published there first. Our points of `nuclearva` (-1.0143096) and `nuclearvf` (-1.0249474) are better than the ones published there (-1.0143049 and -1.0245314).
  - *Number of patterns.* That note counts 12!/3! = 79,833,600 patterns, because the models tie the half-weight nodes in the fixed pairs (1,7) and (11,14). For `nuclearva` we enumerated exactly these. For the other five our programs try all three ways to pair these four nodes, 239,500,800 patterns in all, which include theirs.
  - *Library bound.* The library closes `nuclearva` with a LINDO bound of -1.01423116. Our point is better by 7.7e-5 (relative), so that bound is invalid, though within the usual tolerance.
- Literature labels can be wrong where a source could not be read. For `sfacloc1_3_80`, `3_95`, `4_80`, `4_90` and `4_95` the label "no earlier proof found" rests on the 2014 working paper of Lejeune and Margot (Tepper 2014-E8, runs stopped at a gap of 0.5%). The published version (Oper. Res. 64(4):939-957, 2016) was not available to us.
- For 14 of the 29 `autocorr_bern` instances of the test set, the objective stored in the library is not the autocorrelation energy that the name suggests, not even up to a constant: `30-23`, `30-30`, `35-26`, `35-35fix`, `40-30`, `40-40`, `45-34`, `45-45`, `50-38`, `50-50`, `55-41`, `55-55`, `60-45`, `60-60`. We solve the stored models. The check is `proofs/first/rechecks/autocorr_check.py`. The known optima of the classic problem (up to length 66, [arXiv:1512.02475](https://arxiv.org/abs/1512.02475)) therefore do not settle them.
- `heatexch_gen1`, `heatexch_gen2` and `heatexch_gen3` are ill-posed as stored: a constant in the formula for the mean temperature difference creates a pole, the exchanger area can be driven to zero, and the infimum is not attained. Our values refer to the model as written and have no engineering meaning. The pole was described publicly before, in the documentation of [Discopt](https://github.com/jkitchin/discopt) and in [SECQUOIA/agent-swarm-research](https://github.com/SECQUOIA/agent-swarm-research).
- The constraints of `ngone` are not the distance constraints described on its library page. The stored `kan` models have no exactly feasible point, so for them closed means closed within a feasibility tolerance.
- `waterund28`, `waterno2_24` and `waterful2` have gaps just below 1e-4 (`waterund28`: 9.90e-5). For the `waterno2` instances the piecewise linear underestimators were checked by sampling, and the bound was reduced to allow for the largest error found. This is not a proof, and for `waterno2_24` the size of this reduction decides whether the gap of 1e-4 is met.

If a repeat fails, the instance is taken off the closed list and the change is recorded in `CHANGELOG.md`.

## Contents

| folder | contents |
|---|---|
| `report/` | the report (PDF and LaTeX) |
| `results/instances.csv` | one row per instance with a recorded result (427; three attempted instances left none: `crudeoil_li03`, `crudeoil_li21`, `pooling_epa3`; for `cesam2log`, `ex5_3_3` and `wastewater14m2` only default SCIP was run, which is not counted as an attempt): library bounds, our bounds, evidence, literature status, method, and where to find its programs, command, logs and solution. Status `open` means not closed in this work: 28 of the 87 open rows are closed in the library, and where `our_dual` is a bound taken from the library, column `method` says so |
| `solutions/points/` | solutions in MINLPLib `.sol` format, for every closed instance that has one, and for open instances where a better point was found (still missing: `waternd_fosspoly1`, `waternd_modena`; the solution of `dosemin3d` is in `proofs/first/dosemin3d/`) |
| `solutions/check_points.py` | evaluates the solutions in the original models with CasADi, independently of our own code |
| `programs/` | programs of the first session, with the certificates that are stored |
| `commands/` | the logged shell commands that recorded results; several proofs are short programs inside these files |
| `logs/` | output of the runs |
| `proofs/first/` | proof folders of `popdynm50`, `popdynm100`, `popdynm200`, `ex8_3_7`, `elec50`, `elec100`, `elec200`, `mpbp_05`, `waterund01`, `waterund17`, `waterund18`, `nuclearva`, `nuclearve`, `nuclearvf`, `gabriel10`, `mpbp_21`, `mpbp_30`, `mpbp_33` and `pooling_sppa5` (all versions), of the bounds for `nuclear14`, `nuclear25`, `nuclear49` and for `arki0002`, `kall_ellipsoids_tc05a`, `ex8_3_8`, `gabriel09`, `pooling_sppb0`, `pooling_sppb2`, `pooling_sppc0`, `pooling_sppc1` and `pooling_sppc3` (all versions), `mpbp_34`, `waterund32`, `space960`, `densitymod`, `topopt-mbb_60x40_50` and `topopt-cantilever_60x40_50`, and the repeats of SCIP-based closures (programs, logs, README) |
| `proofs/second/` | packages of the second session, each with a README, certificates, checks and logs |

Column `solution_source` says whether a solution is the library's point or was found in this project.

## Checking the results

    python -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    python get_data.py                                   # library files, about 250 MB

    # solutions (primal side), all or selected instances
    python solutions/check_points.py programs/data/minlplib/x_nl/minlplib/nl
    python solutions/check_points.py programs/data/minlplib/x_nl/minlplib/nl waterund27 ex8_1_5
    # expected for all: 365 of 372 confirmed; seven models exist only as GAMS files and are not read
    # (blendgap, dosemin2d, fct, waternd_blacksburg, waternd_hanoi, waternd_shamir, worst)

    # some bounds that take seconds to minutes
    cd programs
    python ex815.py                                                    # ex8_1_5, rational arithmetic
    python camshape.py                                                 # camshape100 to 800
    python lnts.py                                                     # lnts50 to 400, ball arithmetic
    PYTHONPATH=. python z/chkp.py runs/w2/pc_waterund36_e6.pkl 4       # waterund36: 979 steps replayed in rational arithmetic
    # waterund28: 2264 steps; first download pc_waterund28_w.pkl (1.2 GB) from the release page into runs/w2/ (about 4 minutes, 6 processes)
    PYTHONPATH=. python z/chkp.py runs/w2/pc_waterund28_w.pkl 6
    clang++ -O3 -std=c++17 -o ghg ghg.cpp && python ghg2dp.py 3.3e-5 600 4    # ghg_2veh
    cc -O3 -o sonet/part sonet/part.c && python sonet/solve.py sonet22v4      # exhaustive block enumeration
    cd ../proofs/first/popdynm50
    python pq/prove.py pq/p50f.npz 8                                   # popdynm50: 3743 boxes, ball arithmetic, 8 processes
    cd ../elec200
    TP3CMIN=1e-5 python work/tp3check.py certificates/cert200_44.npz 2e-7 5    # elec200: inequality for all triples, 5 processes
    cd ../../second/faclay60_70_75_80
    python work/sdpver2.py 60 certificates/faclay60_cert.npz           # faclay60: certificate with 484,910 cuts

To find the evidence for one instance, look up its row in `results/instances.csv`:

1. `proof_folder`: if filled, start with the README in that folder.
2. `programs` and `command`: the programs that computed the bound and the logged command that recorded it. Run them from `programs/`; programs in `z/` and `pq/` need `PYTHONPATH=.`.
3. `logs`: the output of the recorded run.

**How much was rerun.** So far 46 closed instances. Column `rerun_from_clean_copy` says `yes` only if the bound was computed again, or its certificate checked again, from a copy of this repository. Everything else is `not yet`: the programs are the ones that were used, but they were written during an exploratory search, are not polished, and some need a path or a compiled helper that you must build first (`programs/*.c`, `programs/*.cpp`). The programs list was traced from the session logs, so it can include helper programs or earlier attempts for the same instance. This holds even more for the improved bounds of open instances, which were traced automatically. The programs for seven open instances of the second session are in `proofs/second/open_instances/`. What they support differs: `elec200` has a certificate with its checker and `telecomsp_nor_sun` multipliers with a verifier in integer arithmetic; the bounds of `space960` and `gabriel09` come from solver runs stopped at a time limit, without a certificate; for `glider400`, `topopt-cantilever_60x40_50` and `topopt-mbb_60x40_50` there are better points but no better bound.

## How this was made

The models were analysed, the programs written and run, and the report drafted by AI agents (Claude, by Anthropic, used through Claude Code), directed by Jiawei Zhang. The report discusses what this does and does not show.

## License

Code: MIT (`LICENSE`). Report, tables, solutions, certificates and logs: CC BY 4.0 (`LICENSE-DATA.md`). MINLPLib is licensed under CC BY 4.0; its model files are not included and are fetched by `get_data.py`.
