# mpbp_05, mpbp_21, mpbp_30: upper bounds and better points (class: solver)

None of the three is closed by this folder; the proofs that close `mpbp_05` and `mpbp_30` are in `../mpbp_05/` and `../mpbp_30/`.

| instance | upper bound | best point |
|---|---|---|
| mpbp_05 | 7708.41 | 7676.156 |
| mpbp_21 (now 12571, see `../mpbp_21/`) | 12603.70 | 12516.608313 |
| mpbp_30 | 8348.95 | 8229.903663 |

`mpbp_05` is solved in Ovalle, Bhatia, Laird, Grossmann, Ind. Eng. Chem. Res. 65(7), 2026 (7676.6339 / 7676.1563). For `mpbp_30` the bound 8348.95 is replaced by 8230.711, see `../mpbp_30/`; the bound published there is 8331.8982. For `mpbp_21` both of our values are better than the published 12692.4159 / 12396.4476.

**Bound.** `programs/mass.py` builds a linear mixed-integer relaxation: amounts in the tanks and on every transfer, one on/off variable per transfer, a tank is never filled and emptied in the same period, supplies must be taken, demand limits, minimum and maximum transfer sizes. Compositions and quality limits are left out. Every feasible point of the instance is therefore feasible here with the same objective value, and the optimum of the relaxation is an upper bound. HiGHS 1.16.1 solves it to optimality.

**Runs.** Logs `*_a` and `*_b`: seeds 1 and 2, with transfers between tanks left out when their material can no longer reach a customer (they only cost money). `*_second_machine`: another computer, seed 7, with these late transfers kept (`LATE=1`). All runs agree to within the solver's gap tolerance of 1e-4. For `mpbp_05` the log of the third run was lost in a restart; its bound was 7708.402.

    LATE=1 python programs/mass.py 21 3000 7 v      # 2 to 6 minutes, one thread; needs get_data.py first

**Points** (`solutions/points/`): neighbourhood search that solves a relaxation around the present plan, best flows by Ipopt, checked on the original model.
