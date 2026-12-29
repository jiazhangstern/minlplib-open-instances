# pooling_sppc0pq, pooling_sppc0stp, pooling_sppc0tp: lower bound -92100

Not closed: the best solution is -88125.0940 (this project), relative gap 4.51 %. The three versions are one problem. Best published bounds we found: -93325.22 (notes of Gusev and Bernal Neira, repository SECQUOIA/agent-swarm-research) and -95124.69 (library, 22 December 2026).

The relaxation, the splits and the check of a node are those of `../pooling_sppa5/README.md`: branch and bound on the share of a terminal in the deliveries of a pool and on the share of a source in its mix. New here are the cuts over all quality rows at once. The search was stopped at the target -92100, it was not meant to close the instance.

## The cuts
Take one pool l with mix q (q >= 0, sum 1), some of its terminals S (here one, or all of them), the deliveries x(t) for t in S and x(R), the sum over the other terminals of the pool, w(i,t) = q(i) x(t), and V(j,t) >= 0, everything else that source j sends to terminal t in S. A cut is a row

    sum a(i,t) w(i,t) + sum b(i) q(i) + sum c(j,t) V(j,t) <= d

that holds for every feasible point. Proof of one cut (`prove()` in `vcut.py`): the box 0 <= x <= X of the deliveries is covered by cells lo <= x <= hi. In every cell there are multipliers >= 0 of expressions that are <= 0 at every feasible point with x in the cell: the limit of a terminal, its 40 quality rows, the limit of the pool, the supply of a source and, in a node, the splits of pool l (also times x(t)-lo(t) or hi(t)-x(t), and products of two splits). After subtracting them, what is left is

    sum_i q(i) [ constant(i) + sum_t x(t) L(i,t) ]  +  sum V(j,t) (c(j,t) - G(j,t)).

c is taken as the smallest G over the cells, so the second part is <= 0; the bracket is linear in every x(t), so its maximum over a cell lies at the ends of the intervals; d is the largest of these maxima, with a margin of 1e-12 of the sum of all absolute terms (far more than the rounding error). `prove()` computes c and d itself, checks that the cells cover the box, and returns which splits were needed; the cut is used only in end nodes whose splits imply these.

The multipliers come from a linear program (`condcut.py`); the proof does not depend on where they come from.

## The check
1. `chkmodel_spp.py` finds all rows and the objective of the relaxation in each of the three original files.
2. `chkrange_spp.py` certifies 62 delivery limits and that terminals 4, 23, 24, 36 and 39 receive (almost) nothing, both for points better than -91500. A point that breaks a limit has a value of at least -91500, so the bound -92100 holds for all feasible points.
3. `vcut.py` replays the tree (774 nodes, 338 end nodes; complete), proves every cut it uses, and proves the value of every end node by weak duality with a bound of the whole rounding error. It uses the search code only to look for multipliers. The stored cuts in `cuts/` only save time.

Full runs, every one over all 338 end nodes with no cut refused: seeds 7 and 11 on the computer that made the tree (smallest values -92099.9651 and -92099.5374, `logs/`) and seed 77 on a second one (-92099.8345, `logs/second_computer/`).

## Tests of the cuts
- `cuttest2.py` (written separately from the check): for 2500 cuts of the root and 2500 cuts of the end nodes the largest violation by a true flow through the pool was searched with alternating linear programs, with all limits read from the rows of the network. Largest value found -1.2e-11; 4170 of the cuts are met to within 0.5, so the search does reach them and the cuts are not loose.
- `tvcut.py`: 1,500 cuts against 199 true solutions of the whole network, none cut off; certificates with a missing cell are refused (300 of 300).
- `chktruec.py`: 1,382 true solutions followed to their end nodes without conflict. In small boxes around the best point the proved value stays below the value of the point.

Evidence class V.

## Commands
Run `get_data.py` in the main folder first. With `PY` = your Python (numpy, scipy, highspy, casadi) and `OMP_NUM_THREADS=1`, in this folder:

```
export INST=c0
xz -dk root_c0.pkl.xz; mkdir r; cp tree/targets.json r/
for f in tree/tree_*.jsonl.xz; do xz -dc $f > r/$(basename $f .xz); done
$PY chkmodel_spp.py c0; $PY chkrange_spp.py c0 -91500; $PY mkrows.py c0 -91500     # writes the limits again
export ROOT=root_c0.pkl CUTS=cuts/cuts
SEED=77 $PY vcut.py r 3 3            # all end nodes, 3 processes
$PY vcut.py r 3 3 60                 # a random sample
$PY cuttest2.py 5 2500
$PY tvcut.py root_c0.pkl best_mixes.npz
VALFILE=r/cut_values_3_s77.npy CUTOFF=-91500 $PY chktruec.py r 3 200 best_mixes.npz
```

To make a tree again (its shape depends on timing, the check does not):

```
$PY prep.py c0 -91500 rng_c0.pkl; $PY rowuse.py 1 240 c0 -91500
$PY cutroot.py c0 -91500 r_c0.pkl 1500 3                                     # solver bound at the root -93397.80 (stopped after 540 s)
LMS=12 LMP=14 LEAST=3 $PY cutroot.py c0 -91500 r2_c0.pkl 1800 3 r_c0.pkl; $PY filt.py r2_c0.pkl root1_c0.pkl 2000                   # -92947.75; used for the first two stages
IPT=1e-3 LMS=8 LMP=8 $PY cutrip.py c0 -91500 r3_c0.pkl 2400 4 root1_c0.pkl; $PY tight.py c0 -91500 r3_c0.pkl root_c0.pkl 2500          # -92929.17 (stopped after 570 s)
CUT=-91500 POOL=root_c0.pkl EP=300 KE=.15 NC=8 LOOK=3 REL=2 N2=0 TMAX=900 CUTO=RND=1,GMIN=20.0,LMS=5,LMP=4,TOL=0.5 $PY treec2.py rc0 3 -92700 -92400 -92100 -91900 -91700 -91600 -91500
```
