# pooling_sppa5 (pq, stp, tp): bound by an own spatial branch and bound, closed

**Recorded: bound -27924.8001; with the point -27922.0748 the relative gap is 9.76e-5 (limit 1e-4).** Tree of 9,281,907 nodes with 3,642,226 end nodes. Two full runs of the separate check with different seeds of the LP solver:

| run | end nodes checked | smallest proved value of a closed / open end node | log |
|---|---|---|---|
| seed 7 | 3,642,226 of 3,642,226 | -27924.8000 / -27924.4733 | `logs/vtree_12.log` |
| seed 77, second computer (Mac, ARM) | 3,642,226 of 3,642,226 | -27924.8000 / -27924.4974 | `logs/second_computer/vtree_12_s77.log` |

The delivery limits hold for points better than -27924.80, so the statement is: every feasible point has a value of at least min(-27924.80, smallest value of an end node), rounded down -27924.8001.

An earlier stage of the same tree (stage 5, 17,008 end nodes) gave -28130.0355 (`logs/vtree_5.log`).

## The problem
The three versions are one problem: 20 sources, 10 pools, 15 terminals. Pool l mixes its sources in shares q(i,l) (sum 1) and delivers y(l,t). The flow of source i through pool l to terminal t is w(i,l,t) = q(i,l) y(l,t). Everything else (supply, demand, capacity, quality limits, cost, direct flows z) is linear in w and z.

## Relaxation of a node
Variables w >= 0, z >= 0 and the mixes q; the linear rows of the file (any subset is allowed; 79 of the 405 are used in the first pass of the check, all in the second); capacity rows sum_t w(i,l,t) <= cap(l) q(i,l).

A node is a list of splits. Both kinds use only that the flows of a pool are a product, with Y(l) = sum_t y(l,t):
- **share of a terminal** s = y(l,t)/Y(l) <= al or >= al. Every source of the pool is spread over the terminals in the same way, so for every source i: sum_t' (1[t'=t] - al) w(i,l,t') <= 0, or >= 0.
- **share of a source** q(i,l) <= al or >= al. For every terminal t: sum_i' (1[i'=i] - al) w(i',l,t) <= 0, or >= 0. The products of (q(i,l) - al) with (limit - y(l,t)) >= 0 and with (cap - Y(l)) >= 0 are linear in w and q and are used as well.
- **products** of a source split and a terminal split of the same pool: (q - al)(s - be) Y is linear in w, and its sign is known in the node.

From stage 10 on, rows w(i,l,t) <= u(l,t) q(i,l) are added where the solution of a node violates them (u: certified limit of the delivery). They hold everywhere, so the tree files do not mention them; the check program finds its own.

A pool without deliveries satisfies both sides, so the two halves of a split always cover everything.

## Files
- `prep.py`: ranges of all flows for points better than the cutoff (only used to leave out columns and for 14 delivery limits). `rowuse.py`: which rows carry a price.
- `sbb.py`: node relaxation, choice of the split (trial solves, learned gains), `dive`: estimate of the tree size. `tree_run.py`: the tree in stages with rising targets, resumable; `mkfront.py`: writes the lists of open nodes again from the tree files. `pair.py`, `se.py`: paired test of settings, estimate of the remaining tree.
- **The check** (shares no code with `sbb.py`): `chkmodel_spp.py` compares the relaxation with the three original files, `chkrange_spp.py` certifies the 14 delivery limits and that four terminals receive nothing, `vtree.py` replays the tree (completeness) and proves the value of every end node by weak duality with a bound of the whole rounding error, `chktrue.py` follows true solutions down the tree.
- `fixleaves.py`: splits end nodes further that the check cannot prove. Not needed for this tree.

### Two passes of the check
The first pass uses the rows chosen by `mkrows.py` (213 of 539, among them 79 of the 405 rows of the files). 26,817 end nodes (0.7%) stay below the target -27924.80 there, the worst at -27973.28, because rows are missing that matter in some regions. The second pass computes these nodes again with all rows. Both values are proved, the larger one counts. After it 10 nodes lie below -27924.80, by less than 4e-5 (the rounding deduction).

### Further tests
- `logs/chktrue_12.log`, `logs/chktrue_12_allrows.log`: 1923 and 1697 true solutions followed to their end nodes, first with the chosen rows, then with all rows; no conflict. The best known solution (-27922.0748) lies in an end node after 85 splits, with the proved value -27924.6897 (chosen rows) and -27924.6547 (all rows): a bound beyond the optimum is not proved.
- `logs/chkrange.log`, `logs/chkrange_s11.log`: the delivery limits with two seeds, equal up to 8e-6.

## Commands
Run `get_data.py` in the main folder first. With `PY` = your Python (numpy, scipy, highspy, casadi), `OMP_NUM_THREADS=1`, in this folder:

```
$PY prep.py a5 -27924.80 rng_a5.pkl
for k in 1 2 3 4; do $PY rowuse.py $k 38; done                 # then add the counts to rowuse_a5.npz
CUT=-27924.80 NC=8 LOOK=3 REL=2 SEP=1 EP=35 $PY tree_run.py run1 4 -28220 -28200 -28180 -28155.4 -28130 -28100 -28070 -28040 -28010 -27980 -27950 -27924.80
$PY chkmodel_spp.py a5; $PY chkrange_spp.py a5 -27924.80; $PY mkrows.py a5 -27924.80
```

The check alone needs only the files of this folder. Unpack the tree (small files, and files in pieces), then run it with both seeds (4 processes, 2 to 4 hours each; an interrupted run goes on where it stopped):

```
mkdir run1; cp tree/targets.json run1/
for f in tree/tree_*.jsonl.xz; do xz -dc $f > run1/$(basename $f .xz); done
for f in tree/tree_*.jsonl.p00.xz; do b=$(basename $f .p00.xz); xz -dc tree/$b.p*.xz > run1/$b; done
$PY vtree.py run1 12 4
SEED=77 $PY vtree.py run1 12 4
$PY vtree.py run1 12 4 6000                                     # a random sample of 6000 end nodes, 2 minutes
$PY chktrue.py run1 12 300 MIXFILES; ALLROWS=1 $PY chktrue.py run1 12 300 MIXFILES
```

`ub_y_a5.json` and `ub_t_a5.json` are the certified limits used in both runs; `chkrange_spp.py` writes them again (they differ by less than 1e-5 from run to run, every version is certified by itself).

`tree_sha256.txt`: checksums of the unpacked tree files. **Second computer**: `chkmodel_spp.py` and `chkrange_spp.py` as well; the 14 delivery limits agree to 2.2e-6. Evidence class V.
