# pooling_sppc3pq, pooling_sppc3stp, pooling_sppc3tp: lower bound -130140

Not closed: the best solution is -128022.2702 (this project), relative gap 1.65 %. The three versions are one problem. Best bound listed in the library for the three versions: -130315.02 (22 December 2026), the same as in the paper of Dey and Gupte (Oper. Res. 63, 2015, Table EC.2).

The relaxation, the splits and the check of a node are those of `../pooling_sppa5/README.md`; the cuts over all quality rows of a terminal at once and their proof are those of `../pooling_sppc0/README.md`. Here there are 60 sources, 30 pools, 40 terminals, 9,116 pooled and 383 direct flows. The search was stopped at the target -130140. This is a small step, and the method does not get much further: the root stops near -130212, and the tree grows by a factor of about 2.6 per 20 units.

**No delivery limits and no cutoff are used** (`ub_t_c3.json` and `ub_y_c3.json` are empty), so the bound is simply the smallest value of an end node, rounded down.

## The check
1. `chkmodel_spp.py` finds all rows and the objective of the relaxation in each of the three original files.
2. `vcut.py` replays the tree (384 nodes, 140 end nodes; complete), proves every cut it uses from its multipliers, and proves the value of every end node by weak duality with a bound of the whole rounding error. It uses the search code only to look for multipliers. The stored cuts in `cuts/` only save time. End nodes that stay below the target are computed again alone, with more rounds of cuts and up to three seeds; every value is a proved one, so the largest counts.

Full runs, every one over all 140 end nodes with no cut refused: seeds 7 and 11 on the computer that made the tree (smallest values -130139.9969 and -130139.9968, `logs/`) and seed 77 on a second one (-130139.9972, `logs/second_computer/`).

## Tests of the cuts
- `cuttest2.py` (written separately from the check): for 2170 cuts of the root and 2500 cuts of the end nodes the largest violation by a true flow through the pool was searched with alternating linear programs, with all limits read from the rows of the network. Largest value found -4.8e-11; 4521 of the cuts are met to within 0.5, so the search does reach them and the cuts are not loose.
- `tvcut.py`: cuts against true solutions of the whole network; certificates with a missing cell are refused.
- `chktruec.py`: 671 true solutions followed to their end nodes without conflict. In small boxes around the best point the proved value stays below the value of the point.

Evidence class V.

## Commands
Run `get_data.py` in the main folder first. With `PY` = your Python (numpy, scipy, highspy, casadi) and `OMP_NUM_THREADS=1`, in this folder:

```
export INST=c3
xz -dk root_c3.pkl.xz; mkdir r; cp tree/targets.json r/
for f in tree/tree_*.jsonl.xz; do xz -dc $f > r/$(basename $f .xz); done
$PY chkmodel_spp.py c3
export ROOT=root_c3.pkl CUTS=cuts/cuts
SEED=77 $PY vcut.py r 4 4            # all end nodes, 4 processes
$PY vcut.py r 4 4 40                 # a random sample
$PY cuttest2.py 9 2500
$PY tvcut.py root_c3.pkl best_mixes.npz
VALFILE=r/cut_values_4_s77.npy CUTOFF=0 $PY chktruec.py r 4 200 best_mixes.npz
```

The search (its shape depends on timing, the check does not). `ub_*_c3.json` and `rng_c3.pkl` hold the plain ranges. Root cuts, each step starting from the cuts of the one before (value at its end, solver):

```
LMS=5 LMP=8 LEAST=-1 $PY cutroot.py c3 -128100 r_c3.pkl 540 3; $PY cutrip.py c3 -128100 r_c3.pkl 7200 1 r_c3.pkl      # -130274.85 (stopped after 2,640 s; several restarts)
LMS=20 LMP=0 IPT=1e-4 $PY cutrip.py c3 -128100 rs_c3.pkl 500 3 r_c3.pkl                                                  # -130216.56
LMS=40 LMP=0 IPT=1e-4 $PY cutrip.py c3 -128100 x_c3.pkl 200 1 rs_c3.pkl; $PY tight.py c3 -128100 x_c3.pkl root_c3.pkl 1500        # -130212.57; -130215.21 with the 670 tight cuts
CUT=-128100 POOL=root_c3.pkl EP=100 KE=1 N2=0 NC=8 LOOK=3 REL=2 TMAX=600 CUTO=RND=1,GMIN=10.0,LMS=12,LMP=4,TOL=0.5 $PY treec2.py rc3 4 -130200 -130180 -130160 -130140
```

The root hardly moves any more: with 12, 24 or 40 cells, or with cuts for pairs of terminals, it gains 1 to 3 units per minute at first and then less. The tree grows by a factor of about 2.6 per 20 units (8, 26, 71, 140 open nodes), so this method does not get much further.
