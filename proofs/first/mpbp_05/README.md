# mpbp_05: upper bound 7676.88, point 7676.156 (closed, class: solver)

Relative gap 9.4e-5. The instance was solved before: Ovalle, Bhatia, Laird, Grossmann, Ind. Eng. Chem. Res. 65(7), 2026, report the bound 7676.6339 and the value 7676.1563. This is an independent proof; MINLPLib lists no bounds for the instance.

**Relaxation** (`programs/cls.py`, function `buildc`). Linear mixed-integer model with the amounts in the tanks and on every transfer, one on/off variable per transfer, no filling and emptying of a tank in the same period, supplies, demands, minimum and maximum transfer size. Only one quality binds (sources 4.35, 3.79 and 0.8; customers' limits 3.25, 3.55 and 4.05). It is carried as "amount times quality" of every content and every outflow, with exact balances. The rule that the outflow has the quality of the content is replaced by weaker rows:

- For every threshold, tank and period an on/off variable says whether the content has at least or at most this quality. The outflow of the next period lies on the same side, and the side can change only while the tank is filled.
- McCormick rows for "quality mass of the outflow times content = quality mass of the content times outflow" between neighbouring thresholds (`MC=1`).

Every row that involves quality is widened by 1e-3. A transfer that could take place one period earlier at the same cost must do so; this loses no optimal value. Every feasible point, shifted by this rule, is feasible in the relaxation with the same objective.

**Proof.** The problem is split by the total number of transfers T: one part for each T from 55 to 68, one for T <= 54, one for T >= 69. Each part gets the row "objective >= 7676.88", and HiGHS 1.16.1 finds it infeasible.

    python run_parts.py 3         # 16 parts, 3 processes; about one hour. Needs get_data.py in the main folder

All 16 parts were settled twice, on two computers and with different seeds. `logs/T*.log` and `logs/summary.txt` are from the second computer, `logs/first_machine_coverage.txt` from the first (number of proofs per part in brackets).

**Checks** (first `mkdir -p work/sol runs; cp ../../../solutions/points/mpbp_05.sol work/sol/`)
- `MC=1 python programs/check_relax.py 05 "mL;mL;" 6 21 sh`: feasible points of the original model, the best one included, must lie in the relaxation with the same objective. 18 points with values from 6583.4 to 7676.156 (seeds 21, 22, 23): none left out.
- Target below the optimum: `MC=1 python programs/cls.py 05 3000 77 "mL;mL;" v th=1e-3 cut=7676.0 T:63:63` must not end in "Infeasible". It finds the value 7676.156.

**Point** (`solutions/points/mpbp_05.sol`): `programs/lns_mix.py`, a neighbourhood search that solves the relaxation around the present plan; best flows for the plan by Ipopt (`programs/nlpfix.py`); checked on the original model.
