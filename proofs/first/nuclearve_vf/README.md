# nuclearve, nuclearvf

All reload patterns of both instances were enumerated twice. The method and the condition are the same as for `proofs/second/nuclearvb_vc_vd`; read the README there first.

| instance | best point | recorded bound | run 1 (`nucenum2.cpp`): target | run 2 (`nucenum_b.cpp`): target | patterns not converged |
|---|---|---|---|---|---|
| nuclearve | -1.0398216799 | -1.0398217999 | 1.0397 | 1.0397 | 0 |
| nuclearvf | -1.0249474133 | -1.0249475333 | 1.0244 | 1.0248 | 0 |

Each run tried 239,500,800 patterns: all three ways to pair the four half-weight nodes. The models allow 79,833,600 of them, with the pairs (1,7) and (11,14). The best patterns use these pairs, and both points satisfy the library models (violation at most 4.4e-16).

The two programs differ in the order of the patterns, the number of inner iterations and the margin for discarding a pattern (200 and 20 times the last change). They share the same code for a single pattern, so the second run is a repeat and not an independent check.

## Run

Put `nuclearve.txt` and `nuclearvf.txt` into `work/nuc/`, then:

    clang++ -O3 -ffast-math -mcpu=native -std=c++17 -o nucenum2 nucenum2.cpp
    clang++ -O3 -ffast-math -mcpu=native -std=c++17 -o nucenum_b nucenum_b.cpp
    ./nucenum2 nuclearvf 1.0244 2 4 7       # name, target, threads, inner iterations, seed of the order
    ./nucenum_b nuclearvf 1.0248 3 3 0

A run took between 24 and 65 minutes. Logs: `enum2_*.log` (run 1), `enum1_*.log` (run 2).

## What is not proved

1. Every pattern must have exactly one equilibrium cycle in the whole region where the reactivities stay positive. This is needed for every pattern, also for those that break the power limit or stay below the target. Test: 20,000 random patterns per instance, 6 starts each, no second cycle found (`uniq_*.log`). The test follows the iteration, so it cannot find a cycle that repels it.
2. The programs use ordinary floating point with `-ffast-math`. There is no interval arithmetic.

## Earlier work

The note `minlp-notes/research-20260922/nuclear-global/assessment.md` in [SECQUOIA/agent-swarm-research](https://github.com/SECQUOIA/agent-swarm-research) (23 September 2026) proposes this enumeration and names the condition. It reports no completed run. The point of nuclearve was published there first; for nuclearvf it has -1.0245314. Its certified bounds without the condition are -1.189370 (nuclearve) and -1.178376 (nuclearvf).
