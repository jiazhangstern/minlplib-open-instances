# pooling_sppb2pq, pooling_sppb2stp, pooling_sppb2tp: lower bound -55250.0881

Not closed: the best solution is -54652.9726, relative gap 1.1 %. The three versions are one problem. Best bound listed in the library for the three versions: -55892.80314 (22 December 2026). We know of no better published bound; Dey and Gupte give 56452.21 (written as a maximisation).

The method is that of `../pooling_sppa5/README.md`, where the relaxation, the splits and the check are explained: branch and bound on the share of a terminal in the deliveries of a pool and on the share of a source in its mix. The search was stopped at the target -55250, it was not meant to close the instance.

- Tree: 761,240 nodes in 7 stages, 351,386 end nodes (4 of them left open at the target). Made with `tree_run.py` with `sbb.py` (splits, stages with rising targets).
- **Check** (shares no code with the search): `chkmodel_spp.py` finds all 787 rows of the relaxation in each of the three original files; `chkrange_spp.py` certifies 40 delivery limits, valid for points better than -55250; `vtree.py` replays the tree (complete) and proves the value of every end node by weak duality with a bound of the whole rounding error. Two full runs with different seeds: on the computer that made the tree (`logs/vtree_7.log`) and on a second one (`logs/second_computer/vtree_7_s77.log`), smallest proved value -55250.088023.
- The delivery limits hold only for points better than -55250. A point that violates them has a value of at least -55250, so the bound -55250.0881 holds for all feasible points.

Evidence class V.

## Commands
Run `get_data.py` in the main folder first. With `PY` = your Python (numpy, scipy, highspy, casadi) and `OMP_NUM_THREADS=1`, in this folder:

```
mkdir run1; cp tree/targets.json run1/
for f in tree/tree_*.jsonl.xz; do xz -dc $f > run1/$(basename $f .xz); done
$PY chkmodel_spp.py b2; $PY chkrange_spp.py b2 -55250   # certified limits, written again
INST=b2 SEED=77 $PY vtree.py run1 7 4                # all end nodes, 4 processes, about 1.5 hours
INST=b2 $PY vtree.py run1 7 4 2000                   # a random sample
```

To make a tree again:

```
$PY prep.py b2 -55250 rng_b2.pkl
INST=b2 CUT=-55250 NC=8 LOOK=3 REL=2 SEP=1 EP=70 KE=.15 NEAR=.1 TMAX=40 $PY tree_run.py run2 4 -56200 -55900 -55700 -55550 -55450 -55350 -55250
```
The recorded tree was made with KE=0 and NEAR=0, except for five nodes of the last stage that were run again (`redo.py`).
