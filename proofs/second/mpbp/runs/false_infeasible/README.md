# The false "infeasible" on one part of mpbp_07

The part contains a verified point worth 3631.4849; the cutoff was 3631.30. All runs use seed 9 and equations that are not widened.

| log | setting | result |
|---|---|---|
| `FALSE_07_seed9.log` | default, first run | infeasible (wrong) |
| `default_07_seed9_again.log` | default, second run with the packaged `mpc.py` | infeasible after 627 nodes (wrong) |
| `varboundrelax_b_07_seed9.log` | `constraints/nonlinear/varboundrelax = b` | finds 3631.4849; bound 3631.4850 at the time limit of 1500 s |

`mpc_before_widening.py` is the model program as it was at the time of the first run. The last two runs are one part and one seed, so they do not prove the cause.
