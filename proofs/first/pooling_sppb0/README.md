# pooling_sppb0pq, pooling_sppb0stp, pooling_sppb0tp: lower bound -44000.1000

Not closed: the best solution is -43412.4119 (from the library), relative gap 1.35 %. The three versions are one problem. Best bound listed in the library for the three versions: -44564.91548 (22 December 2026). The best other published bound we found is -45047.42 (notes of Gusev and Bernal Neira, repository SECQUOIA/agent-swarm-research).

The method is that of `../pooling_sppa5/README.md`, where the relaxation, the splits and the check are explained: branch and bound on the share of a terminal in the deliveries of a pool and on the share of a source in its mix. The search was stopped at the target -44000, it was not meant to close the instance.

- Tree: 1,309,521 nodes in 6 stages, 552,509 end nodes; 1,468 of them lie within 0.1 of the target and were left open. Made with `tree_run.py` and `sbb.py`.
- **Check** (shares no code with the search): `chkmodel_spp.py` finds all rows of the relaxation in each of the three original files; `chkrange_spp.py` certifies 30 delivery limits and that terminals 0, 11, 14, 18 and 19 receive nothing (at most 6e-5), both for points better than -44000; `vtree.py` replays the tree (complete) and proves the value of every end node by weak duality with a bound of the whole rounding error. Smallest proved value -44000.099950. Runs: two full runs with different seeds: the computer that made the tree (`logs/`) and a second one (`logs/second_computer/`).
- The limits hold only for points better than -44000. A point that violates them has a value of at least -44000, so the bound -44000.1000 holds for all feasible points.

Evidence class V.

## Commands
Run `get_data.py` in the main folder first. With `PY` = your Python (numpy, scipy, highspy, casadi) and `OMP_NUM_THREADS=1`, in this folder:

```
mkdir run1; cp tree/targets.json run1/
for f in tree/tree_*.jsonl.xz; do xz -dc $f > run1/$(basename $f .xz); done
$PY chkmodel_spp.py b0; $PY chkrange_spp.py b0 -44000   # certified limits, written again
INST=b0 SEED=77 $PY vtree.py run1 6 4                # all end nodes, 4 processes
INST=b0 $PY vtree.py run1 6 4 2000                   # a random sample
```

To make a tree again:

```
$PY prep.py b0 -44000 rng_b0.pkl
INST=b0 CUT=-44000 NC=8 LOOK=3 REL=2 SEP=1 EP=200 KE=.15 NEAR=.1 TMAX=40 $PY tree_run.py run2 4 -44500 -44400 -44300 -44200 -44100 -44000
```
