# pooling_sppc1pq, pooling_sppc1stp, pooling_sppc1tp: lower bound -112200

Not closed: the best solution is -104095.8354 (this project), relative gap 7.79 %. The three versions are one problem. Best bound listed in the library for the three versions: -117066.38 (22 December 2026); we found no other published bound.

The relaxation, the splits and the check of a node are those of `../pooling_sppa5/README.md`; the cuts over all quality rows of a terminal at once and their proof are those of `../pooling_sppc0/README.md`. Here there are 60 sources, 30 pools, 40 terminals, 4,770 pooled and 297 direct flows. The search was stopped at the target -112200, it was not meant to close the instance.

**No delivery limits and no cutoff are used** (`ub_t_c1.json` and `ub_y_c1.json` are empty), so the bound is simply the smallest value of an end node, rounded down.

## The check
1. `chkmodel_spp.py` finds all rows and the objective of the relaxation in each of the three original files.
2. `vcut.py` replays the tree (3,452 nodes, 1,234 end nodes; complete), proves every cut it uses from its multipliers, and proves the value of every end node by weak duality with a bound of the whole rounding error. It uses the search code only to look for multipliers. The stored cuts in `cuts/` only save time.

Full runs, every one over all 1,234 end nodes with no cut refused: seeds 7 and 11 on the computer that made the tree (smallest values -112199.9582 and -112199.9717, `logs/`) and seed 77 on a second one (`logs/second_computer/`). In the third run one end node of the 1,234 (number 307) reached only -112202.3228, because the search for further cuts stopped early; this is a valid but weaker value. Computed alone with `onenode.py` it was proved above the target six times out of six (seeds 7, 77 and 78, values between -112199.5532 and -112198.9379), and seeds 7 and 11 had proved it as well. With it the smallest value of the third run is -112199.9751.

## Tests of the cuts
- `cuttest2.py` (written separately from the check): for 2255 cuts of the root and 2500 cuts of the end nodes the largest violation by a true flow through the pool was searched with alternating linear programs, with all limits read from the rows of the network. Largest value found -8.7e-12; 4512 of the cuts are met to within 0.5, so the search does reach them and the cuts are not loose.
- `tvcut.py`: cuts against true solutions of the whole network; certificates with a missing cell are refused.
- `chktruec.py`: 1,229 true solutions followed to their end nodes without conflict. In small boxes around the best point the proved value stays below the value of the point.

Evidence class V.

## Commands
Run `get_data.py` in the main folder first. With `PY` = your Python (numpy, scipy, highspy, casadi) and `OMP_NUM_THREADS=1`, in this folder:

```
export INST=c1
xz -dk root_c1.pkl.xz; mkdir r; cp tree/targets.json r/
for f in tree/tree_*.jsonl.xz; do xz -dc $f > r/$(basename $f .xz); done
$PY chkmodel_spp.py c1
export ROOT=root_c1.pkl CUTS=cuts/cuts
SEED=77 $PY vcut.py r 5 4            # all end nodes, 4 processes
SEED=78 $PY onenode.py              # end nodes that the run with seed 77 left below the target
$PY vcut.py r 5 4 60                 # a random sample
$PY cuttest2.py 7 2500
$PY tvcut.py root_c1.pkl best_mixes.npz
VALFILE=r/cut_values_5_s77.npy CUTOFF=0 $PY chktruec.py r 5 200 best_mixes.npz
```

The search (its shape depends on timing, the check does not). `ub_*_c1.json` and `rng_c1.pkl` hold the plain ranges; `rowuse_c1.npz` was written by a short run of the tree (`ROWUSE=... prof3.py -113350`). Root cuts, one process unless stated, each step starting from the cuts of the one before (value at its end, solver):

```
LMS=5 LMP=6 $PY cutrip.py c1 -104200 rr_c1.pkl 10000 1                                                # -114528 (stopped after 6,850 s)
LMS=20 LMP=0 IPT=1e-4 $PY cutrip.py c1 -104200 rs_c1.pkl 14000 1 rr_c1.pkl                            # stopped, then LMS=24: -114037.8
PAIRS=5 LMQ=12 LMS=20 LMP=0 IPT=1e-4 $PY cutrip.py c1 -104200 rp_c1.pkl 12000 1 rs_c1.pkl             # -113883.6 (1,070 s)
PAIRS=6 LMQ=14 LMS=24 LMP=5 IPT=1e-4 $PY cutrip.py c1 -104200 rq_c1.pkl 2700 4 rp_c1.pkl              # -113724.7 (1,130 s, 4 processes)
$PY tight.py c1 -104200 rq_c1.pkl root_c1.pkl 1500; $PY mkrows.py c1 -104200                          # -113726.66 with the 755 tight cuts
CUT=-111500 POOL=root_c1.pkl EP=250 KE=1 NC=8 LOOK=3 REL=2 N2=0 TMAX=900 CUTO=RND=1,GMIN=60.0,LMS=12,LMP=4,TOL=0.5 $PY treec2.py rc1 4 -113300 -113000 -112700 -112400 -112200 -112000 -111800 -111500
```
