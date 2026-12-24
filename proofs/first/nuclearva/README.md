# nuclearva

The 79,833,600 reload patterns that the model allows were enumerated twice. The method and the condition are the same as for `proofs/first/nuclearve_vf`; read "What is not proved" there first.

| | run 1 (`nucenum_b_tie.cpp`) | run 2 (`nucenum2_tie.cpp`) |
|---|---|---|
| target | 1.0141 | 1.0140 |
| patterns, not converged | 79,833,600, 0 | 79,833,600, 0 |
| best pattern within the power limit | 1.0143095795 | 1.0143095795 |

Recorded bound -1.0143096995, point -1.0143095795 (`nuclearva.sol`, violation 3.2e-15 in the library model).

Only the pairs (1,7) and (11,14) of half-weight nodes are used, as the model requires. An enumeration with all three pairings also finds patterns up to 1.0146273, but the model does not allow them.

The library closes this instance with LINDO's bound -1.01423116. The point above is better by 7.7e-5 (relative), so that bound is invalid, but within the usual tolerance of 1e-4. The point -1.01430486 was published before in [SECQUOIA/agent-swarm-research](https://github.com/SECQUOIA/agent-swarm-research).

## Run

Put `nuclearva.txt` into `work/nuc/`, then:

    clang++ -O3 -ffast-math -mcpu=native -std=c++17 -o nucenum_b_tie nucenum_b_tie.cpp
    clang++ -O3 -ffast-math -mcpu=native -std=c++17 -o nucenum2_tie nucenum2_tie.cpp
    ./nucenum_b_tie nuclearva 1.0141 3 3 0       # name, target, threads, inner iterations, seed of the order
    ./nucenum2_tie nuclearva 1.0140 3 4 7

Test for a second equilibrium: 20,000 random patterns, 6 starts each, none found (`uniq_nuclearva.log`).
