# pooling_sppa5 (pq, stp, tp): bound by an own spatial branch and bound

**Recorded: bound -28130.0355** (stage 5 of the tree: 49,029 nodes, 17,008 end nodes). Check output in `logs/vtree_5.log`: tree complete, closed end nodes >= -27924.3510, open end nodes >= -28130.0354 (smallest value -28130.03541, rounded down), largest rounding bound 3.1e-5. The delivery limits hold for points better than -27924.80, so the statement is: every feasible point has a value of at least min(-27924.80, -28130.0355).

**Goal, not reached:** -27924.86, which with the known point -27922.0748 would be a relative gap below 1e-4. The tree goes on; the part beyond stage 5 is not checked and not kept here.

## The problem
The three versions are one problem: 20 sources, 10 pools, 15 terminals. Pool l mixes its sources in shares q(i,l) (sum 1) and delivers y(l,t). The flow of source i through pool l to terminal t is w(i,l,t) = q(i,l) y(l,t). Everything else (supply, demand, capacity, quality limits, cost, direct flows z) is linear in w and z.

## Relaxation of a node
Variables w >= 0, z >= 0 and the mixes q; the linear rows of the file (any subset is allowed, 79 of 405 are used); capacity rows sum_t w(i,l,t) <= cap(l) q(i,l).

A node is a list of splits. Both kinds use only that the flows of a pool are a product, with Y(l) = sum_t y(l,t):
- **share of a terminal** s = y(l,t)/Y(l) <= al or >= al. Every source of the pool is spread over the terminals in the same way, so for every source i: sum_t' (1[t'=t] - al) w(i,l,t') <= 0, or >= 0.
- **share of a source** q(i,l) <= al or >= al. For every terminal t: sum_i' (1[i'=i] - al) w(i',l,t) <= 0, or >= 0. The products of (q(i,l) - al) with (limit - y(l,t)) >= 0 and with (cap - Y(l)) >= 0 are linear in w and q and are used as well.
- **products** of a source split and a terminal split of the same pool: (q - al)(s - be) Y is linear in w, and its sign is known in the node.

A pool without deliveries satisfies both sides, so the two halves of a split always cover everything.

## Files
- `prep.py`: ranges of all flows for points better than the cutoff (only used to leave out columns and for 14 delivery limits). `rowuse.py`: which rows carry a price.
- `sbb.py`: node relaxation, choice of the split (trial solves, learned gains), `dive`: estimate of the tree size. `tree_run.py`: the tree in stages with rising targets, resumable. `pair.py`: paired test of settings.
- **The check** (shares no code with `sbb.py`): `chkmodel_spp.py` compares the relaxation with the three original files, `chkrange_spp.py` certifies the 14 delivery limits and that four terminals receive nothing, `vtree.py` replays the tree (completeness) and proves the value of every end node by weak duality with a bound of the whole rounding error, `chktrue.py` follows true solutions down the tree.

## Commands
Run `get_data.py` in the main folder first. With `PY` = your Python (numpy, scipy, highspy, casadi), `OMP_NUM_THREADS=1`, in this folder:

```
$PY prep.py a5 -27924.80 rng_a5.pkl
for k in 1 2 3 4; do $PY rowuse.py $k 38; done                 # then add the counts to rowuse_a5.npz
CUT=-27924.80 NC=8 LOOK=3 REL=2 EP=35 $PY tree_run.py run1 4 -28220 -28200 -28180 -28155.4 -28130 -28100 -28070 -28040 -28010 -27980 -27950 -27924.80
$PY chkmodel_spp.py a5; $PY chkrange_spp.py a5 -27924.80; $PY mkrows.py a5 -27924.80
$PY vtree.py run1 STAGE 4
$PY chktrue.py run1 STAGE 60 MIXFILES
```

`tree/` holds the five finished stages (unpack with `xz -dk tree/*.xz`); the full check of the recorded bound is `$PY vtree.py tree 5 1` (7 minutes on one processor). `ub_y_a5.json` and `ub_t_a5.json` are the certified limits used in that run; `chkrange_spp.py` writes them again (they differ by less than 2e-6 from run to run, every version is certified by itself).


**Second computer** (Mac, ARM; `logs/second_computer/`): `chkmodel_spp.py`, `chkrange_spp.py` and the full `vtree.py tree 5` gave the same bound, all 17,008 end nodes checked. Evidence class V.
