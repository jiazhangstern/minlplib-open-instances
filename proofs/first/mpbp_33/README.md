# mpbp_33: upper bound 8040 (class: solver), best point 7992.5514

**Not closed** (relative gap 5.9e-3).

**Relaxation** (`programs/cls.py`, function `buildc`, option `ph`): the linear mixed-integer model described in `../mpbp_34/README.md`, with two thresholds for the quality of every tank content: the customer's limit 0.45977 and 0.45. The threshold just below the limit matters, because the best relaxed plans keep their contents exactly at the limit. Every feasible point, shifted as described there, is feasible here with at least its objective value.

**Proof.** The parts are given by the number T of transfers up to the last supply: at most 33, each number from 34 to 44, and at least 45. T = 36 to 39 are split again by the number S of transfers from supplies: at most 27, each number from 28 to 36, and at least 37. Each of the 53 parts gets the row "objective >= 8040", and HiGHS 1.16.1 finds it infeasible. The bound was proved on two computers with different seeds and different splits by S (`logs/T_*.log` and `logs/summary.txt`: second computer; `logs/first_machine_coverage.txt`: first).

    python run_parts.py 4        # 4 processes, about an hour; needs get_data.py in the main folder

**Check.** `programs/check_ph.py`: true points of the original model must lie in the relaxation with at least their value (first `mkdir -p work/sol runs; cp ../../../solutions/points/mpbp_33.sol work/sol/`):

    QMARGIN=0 MC=0 SEC=50 python programs/check_ph.py 33 "m0.45,0.45977011494252873" 6 55

Six points with values from 3909.1 to 7992.6, the best point included: none left out (`logs/contain.log`).

**What is missing:** the relaxation has plans worth up to 8036.8 that true flows do not reach.
