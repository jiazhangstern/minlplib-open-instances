# Lower bound for pooling_sppb5 by counting pools

**Status: proved by computer, evidence class V** (fractions for the data, floating point with proven rounding-error bounds for the rest; the programs themselves are not formally verified). The programs were written for this case; no earlier proof is known to us.

## Claim

Every feasible point of `pooling_sppb5pq` (and so of `stp` and `tp`, which describe the same problem) has a value of at least
**-60693.9747** (-60696.36119044 + 2.3865, rounded down). With the recorded point -60687.90654959 the relative gap is 9.99895e-5, just below 1e-4.

The point has loss 8.4546, so a proved loss of 2.3859 is what the limit 1e-4 needs. The relaxation of step 3 cannot give more than about 2.98: it has true solutions with that loss (`sols/nlpr_*.npz`, found by `nlpr.py`; numeric). An earlier try with 4.999 had to fail for this reason (its unfinished tree is not kept here).

## The argument

Let LB = -60696.36119044 be the optimal value of the *blending LP* (flows source -> terminal, pooled `f` and direct `z`, with the supply, demand and quality rows of the model and no pools).
The *loss* of a point is its value minus LB. Assume a point with loss <= 2.3865.

1. **Every point gives a point of the blending LP** with the same value (add the flows over the pools). `chkmodel3.py` compares row by row with each of the three original files (`pq`, `tp`, `stp`): all 770 rows and the cost agree, the flows of every pool are a product of a source part and a terminal part, and all capacities are at most 186.
2. **Loss identity.** With the LP multipliers `pi >= 0` and reduced costs `d >= 0`: loss = d.(f,z) + pi.(u - M(f,z)). So all 1017 flows lie in narrow ranges [lo, hi]. 67 pooled pairs (source, terminal) have lo > 0.05 ("needed"), 70 pooled flows are zero, 17 terminals need a certain amount of pooled flow.
   `chkin2.py` checks every number used here by weak duality in rational arithmetic (`fractions.Fraction`); the LP solver only proposes the multipliers. It was run for the larger loss 2.399, which covers 2.3865.
3. **Pools.** The flows of one pool are w_it = x_i*y_t with sum x = 1, y >= 0, and sum y <= capacity. All 17 capacities are at most 186; every pool gets 186 units and all arcs. This is a relaxation, and the 17 pools are now identical.
4. **Cover cuts.** If a pair (or a terminal) needs b units in total and one pool gives at most c, then with k = ceil(b/c)-1 and r = b-kc: sum over the pools of min(1, flow/r) >= k+1.
5. **Counting.** For multipliers of the rows in 1, 2 and 4 (with the right signs) every solution satisfies  sum over the pools of V(pool) >= D0,  where V is an explicit function of the products w_it. If V <= v_c for every pool of class c and the v_c of the 17 pools add up to less than D0, the assumption is false.
6. **Branching.** Two kinds of split are used.
   - *Needed pair* p = (i,t): either no pool carries lo_p/2 of it (then at least two pools carry it), or the pool that carries the most of it carries at least lo_p/2, every other pool at most hi_p/2. In the second case this pool is one of the pools already named in the node, or a new one.
     A merge with a named pool is left out only if the identity w(i,t)*w(j,u) = w(i,u)*w(j,t) makes it impossible. A node with 18 named pools is closed.
   - *One quantity of one named pool is at most b, or at least b* (used when nearly all 17 pools are named). The quantity is a single flow w_it, the whole delivery y_t to a terminal (written with source -1), or the share x_i of a source (written with terminal -1). For a single flow >= b the other pools together carry at most hi_it - b.
     The whole deliveries and shares were decisive: splits on single flows alone gained almost nothing once all pools were named.
7. **Bound on V** for a class of pools: branch and bound over boxes of (x,y). In every box an LP with McCormick rows for the products and the products of sum x = 1 and sum y <= 186 with y_t and x_i. The value of a box is *recomputed from the row multipliers by weak duality over the box*, so an inaccurate LP can only make it weaker. A box is dropped as empty only with a multiplier vector that proves it, or when its limits contradict each other.
   For pools without limits on deliveries or shares, sources and terminals without a positive price may be left out (the rest can be rescaled). With such limits nothing may be rescaled; there all sources stay in.

**Arithmetic.** The tree program closes a node with double precision and a margin of 1e-4 in the count. This alone is not the proof. The proof is the check of the finished tree by `verify_rig.py`, which does not trust rounding anywhere:
- the inputs (steps 1 and 2) are compared or computed in rational arithmetic;
- for every closed node the stored multipliers are taken as exact binary numbers; the prices, the loss budget and D0 are computed with fractions, prices rounded up and D0 down (`cert_rig.exact`);
- the value of every box is the weak-duality value plus a proven bound of its whole rounding error (largest one 2.0e-9); all limits of the boxes are rounded outward;
- the node is closed only if the exact sum exceeds 17 + 1e-6;
- the tree is tested for completeness with fractions.

## Files

- `bbc.py` (relaxation, ranges, column generation; `cov.py`, `tree.py`, `gpf.py`: helper functions), `cert3.py` (certificate of a node: steps 5 and 7), `prove8.py` (the tree; the set-up of a worker is in `prove3.py`). `agg.py`, `agg2.py`, `alt.py`, `net.py`, `compact.py` read the model and compute the ranges.
- **The proof:** `nodes_seed3.jsonl.xz` (238 nodes, 131 closed): one line per node with the split (`pair` with the excluded merges `nofit`, or `flow` = [pool, source, terminal, b]), the children and, for closed nodes, the multipliers. `cert_rig.py`, `verify_rig.py`: the rounding-safe check; `verified_rig_seed3.jsonl.xz`: its result for every closed node.
- **A second, independent tree:** `nodes.jsonl.xz` (841 nodes, 507 closed; seed 2, grown while the programs were still changing). `verify.py` with `cert.py` and `cert_slow.py` certified every closed node again in double precision with margins, other tolerances and other LP seeds (`verified.jsonl.xz`). The first 239 without the capacity rows of step 7, the others with them (`CAPR=1`); nine nodes that were too tight for it in time were split once more and their children confirmed.
- All certificates share the description of the node's limits (`bbc.py`: `Prob`, `caps`, `extra`). That part is covered by `chkleaf.py`, which rebuilds the limits from the node description, and by the tests with true solutions.
- `chkmodel3.py`, `chkin2.py`: tests of the model and of the inputs. `chkrel.py`, `chkval4.py`: tests with true solutions of the simplified and of the original network (`sols/`).
- `chkleaf.py`: attack on the closed nodes, written separately. `logs/`: output of all checks.

## Commands

Run `get_data.py` in the main folder first. The folder uses `nl.py` and `pool2.py` of `programs/`; in a copy elsewhere set `MINLPROOT` to that folder. With `OMP_NUM_THREADS=1` and `PY` = your Python (numpy, scipy, numba, highspy, casadi):

```
for k in 0 1; do $PY agg2.py 2.4 $k 2; done                  # ranges for loss 2.4 (agr_2.4_0.pkl, agr_2.4_1.pkl)
$PY chkmodel3.py                                             # relaxation against the three original files
$PY chkin2.py 2.4 2.399                                      # all limits in rational arithmetic
BUDGET=2.387 SEED=3 $PY prove8.py 2.4 200000 4 s3            # the tree, about 3.5 processor hours; can be stopped and started again
mkdir s3; xz -dc nodes_seed3.jsonl.xz > s3/nodes.jsonl       # or the stored tree
VTL=1800 $PY verify_rig.py s3 4                              # the rounding-safe check, about 1 processor hour
BUDGET=2.387 $PY chkleaf.py s3 0 1                           # attack on the closed nodes
mkdir q25; xz -dc nodes.jsonl.xz > q25/nodes.jsonl           # the other tree
BUDGET=2.387 CAPR=1 VTL=900 $PY verify.py 2.4 q25 4          # its check in double precision, several processor hours
for k in 0 1 2; do BUDGET=2.387 $PY chkleaf.py q25 $k 3; done
for k in 0 1; do $PY agg2.py 3.2 $k 2; $PY agg2.py 12.6 $k 2; done
$PY chkrel.py 3.2 31 20 rig ; $PY chkrel.py 3.2 21 40 ; $PY chkrel.py 3.2 23 14 slow     # target above the optimum of the simplified network
$PY chkval4.py 12.6 33 40 rig ; $PY chkval4.py 12.6 1 60     # the same with solutions of the original network
```

## Checks

All logs are in `logs/`.

| check | result |
|---|---|
| `chkmodel3.py`: relaxation against the three original files | 770 rows and the cost agree in each |
| `chkin2.py 2.4 2.399`: every range, rational arithmetic | 1017 flows and 17 terminals, 0 violations |
| `verify_rig.py s3`: tree complete, every closed node with proven rounding bounds | 238 nodes, **131 of 131 closed nodes confirmed** |
| `verify.py q25`: the other tree, double precision, second implementation | 841 nodes, 507 of 507 closed nodes confirmed |
| `chkleaf.py`: limits of all pools rebuilt from the node description; feasible pool patterns with large V searched with plain LPs. The count must stay above 17 | limits identical in both trees. Seed 3: 74 nodes attacked, smallest count 17.0075. Other tree: 407 nodes, 17.0020. Not attacked: nodes without exactly 17 named pools (54 and 92) and nodes where no feasible pattern was found for some pool (3 and 8) |
| `chkrel.py 3.2`: true solutions of the simplified network (loss 2.98 to 3.13), random branching and limits, target above their loss | no node with a true solution was closed: 50 tests with the rounding-safe certificate, 134 with the others |
| `chkval4.py 12.6`: the same with solutions of the original network | no node with a true solution was closed: 40 tests with the rounding-safe certificate, 60 with the others |

**Second computer** (Mac, ARM; `logs/second_computer/`): for the tree with seed 3, on which the proof rests, all 131 closed nodes confirmed by `verify_rig.py` and also by `verify.py` with another seed; `chkmodel3.py`, `chkin2.py`; `chkrel.py 3.2` with new seeds (20 tests rounding-safe, 30 others): no node with a true solution was closed. For the older, larger tree 506 of 507 closed nodes were confirmed again there by `verify.py`; the last one (509) was stopped unfinished after 78 processor minutes. The proof does not need that tree.

What the checks do not cover: nobody outside has read the argument or the programs yet. The gap is only just below 1e-4 (9.99895e-5), so the case is closed at that limit and not beyond it.
