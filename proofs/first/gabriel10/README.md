# gabriel10 (max): closed; point 238.355914, bound 238.37971 (solver, `core/`), 238.818001 (recomputed from dual values, this folder)

**The proof that closes the instance is in `core/`** (relative gap 9.98e-5, evidence class S). The rest of this file explains the weaker bound 238.818001, which does not need a solver to be trusted, and the facts about the model that both use. Published values: point 236.84, bound 239.2849144. No earlier proof known to us.

## The model
16 blend tanks over 20 periods (320 states), 3 supply tanks, 2 demand tanks, 3 direct lines from supply to demand, 10 qualities. Every flow has a switch (binary with a cost). For a state `s` (tank, period) the file has a balance `I_s = I_s' + sum(in) - sum(out)` and, for each quality `k`, the same balance with every flow multiplied by the quality of its origin. A tank may not receive and send in the same period, and a delivery to a demand needs the quality of the tank to be within limits.

## The relaxation
There are 19 *components*: the 3 supplies and the 16 initial lots, each with 10 known qualities. Every quality vector in the model is a mixture of them. Variables: all variables of the model except the qualities, the shares `p[s,i] >= 0`, `sum_i p[s,i] = 1`, and the component flows `g[f,i]` of the flows `f` that leave a state.

    sum_i g[f,i] = f,   g[f,i] <= U_f p[s,i],   g[f,i] >= f - U_f (1 - p[s,i])          (from g[f,i] = p[s,i] f, 0 <= f <= U_f)
    balance of every state for every component
    quality limits:  sum_i a q[i,k] p[s,i] <= u + (the switch term of the file)   and   sum_i (a q[i,k] - u) g[f,i] <= 0

together with all linear rows of the file that contain no quality; binaries are relaxed to [0,1].

## Why the maximum over the relaxation is an upper bound
Take any feasible point of the original model.

1. **Switches.** Turn off every switch whose flow is zero. The switch is binary, its cost is not positive in the objective, and the only rows in which a smaller switch could do harm are `flow <= U * switch` (`facts10.py`, "rows in which a smaller binary is not harmless": only these), which hold for flow zero. The point stays feasible and its value does not fall.
2. **Shares.** Define `p` period by period: the component balance gives the amounts in a state; if its inventory is positive, divide by it. By induction the quality of the state equals `sum_i p[s,i] q[i,k]`, because the quality rows are exactly the balance rows weighted with qualities (`facts10.py`, "quality rows match the balance"; largest difference 1.7e-16, the rounding of a quotient of decimal data).
3. **States with zero inventory.** Their quality variables can take any value in the model, so step 2 says nothing about them. They do no harm: in the next period nothing can leave the tank. If something left, the tank could not receive in the same period (`facts10.py` finds an exclusion row for each of the 93024 pairs), so the inventory would become negative. All flows out of the state are therefore zero, including the inventory itself, their switches are off by step 1, and with the switch off the quality limit holds for every mixture ("quality rows with the binary off": excess 0). So any shares will do, for example those of a single component; the products are zero.
4. **Products.** With `g[f,i] = p[s,i] f` all rows of the relaxation hold. The rows `sum_i (a q - u) g <= 0` hold because either the flow is zero or its switch is on and the limit holds for `p`. The switch in a quality limit is always the one of the flow that leaves that state (`facts10.py`, last line: 0 exceptions).

What `facts10.py` checks from the `.nl` file: the match of quality and balance rows; that each outflow has the quality of the previous state of the same tank (or the initial quality in the first period); the exclusion of receiving and sending; the switches; step 1; step 3; that the bounds of the quality variables are implied by the mixtures; finite flow bounds and lower bounds at least 0.

`points10.py` writes known feasible points in the columns of the relaxation: all rows hold (at most 1.1e-9, the violation of the point itself), and the value is the same, or larger where unused switches were on.

## The bound from the duals
For any `y`: `c x = y'Ax + (c - A'y) x <= sum_i max(y_i lo_i, y_i hi_i) + sum_j max(r_j l_j, r_j u_j)`. Every column has finite bounds, so every `y` gives a valid bound; the solver need not be trusted. `dual.py` evaluates this with a margin for the rounding of `r` and of the sums (floating point with error bounds, not exact arithmetic). The file `.mps` is written with 15 digits. Evidence class F: floating point with an allowance for rounding, not exact arithmetic. The recorded value is rounded up from 238.81800004. Control: with all duals zero the bound is 8274.5, with duals disturbed by 1 % at least 270; a value below the optimum of the relaxation (238.8179995) cannot come out, and the best point lies 0.60 below it.

## Commands
Run `get_data.py` in the main folder first. Then, in this folder (Python with numpy, scipy, pandas, highspy and pyscipopt; the checks take about a minute). The `.mps` file has 103 MB and is not stored.

```
export OMP_NUM_THREADS=1 PYTHONPATH=deps
python facts10.py gabriel10                              # the facts used by the argument, read from the .nl file
python export10.py gabriel10 g10.mps                     # writes the relaxation
python dual.py g10.mps check dual_238.818.npz            # recomputes the bound from the stored duals, no solver
python points10.py g10.mps point_*.npy                   # known feasible points satisfy the relaxation
python dual.py g10.mps new_dual.npz                      # optional: solves the relaxation again (about 2 minutes)
```

`deps/` holds the model reader.

Expected: 0 exceptions, `SAFE BOUND 238.81800004...`, no violation above 1.1e-9.

## The point
The best point, 238.355914 (`point_238.355914.npy`, all variables in `solutions/points/gabriel10.sol`), comes from a small mixed-integer model with the contents of tank 8, followed by SCIP with exact contents; these programs are not included, the point can be checked on its own. The rest of this section describes the earlier point 238.22.

A bound of 238.62211 published here on 27 December 2026 was withdrawn on 28 December because of a programming error (see `CHANGELOG.md`). The bound 238.818001 does not use that program.

A tank that never delivers needs no quality at all. `cls.py SECONDS 13` solves the flow model (all rows without qualities, `flow.py`, HiGHS) with deliveries from tank 13 only; `sim.py` computes the true contents (two deliveries missed a limit by 0.04); `exact.py` lets SCIP repair the plan with the contents of tank 13 modelled exactly and gives 238.137062 after 130 s. `cm.py 420 1 1 13` then gave 238.22: flow model with integer counters for the number of lots (`lots.py`) and the envelopes of the component flows for tank 13 only; the true contents meet every limit, so the point is feasible as it is (violation 4e-16). These programs were run from a working folder and contain its paths (`../gab`, `work`); they are here as a record and are not needed for the checks.

`benders.py`, `joint.py`: experiments that combine the relaxation with integrality (238.753 as a linear relaxation, about 238.758 with branching; solver, not recorded).
