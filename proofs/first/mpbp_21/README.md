# mpbp_21: upper bound 12571 (class: solver), best point 12501.378572

**Not closed** (relative gap 5.57e-3). It replaces the bound 12603.68, which came from the same kind of model without any quality (`../mpbp_bounds/`).

**Relaxation** (`programs/cls.py`, function `buildc`): the linear mixed-integer model described in `../mpbp_34/README.md`. The proportional mixing is replaced, for the tanks of the first layer only, by one on/off variable per tank and period: the content has quality at least 4.35 or at most 4.35, the outflow of the next period lies on the same side, and the side can only change while the tank is filled. All other tanks have no such condition. Every feasible point, shifted as described there, is feasible here with the same objective value.

**Proof.** The parts are given by the total number T of transfers: at most 57, each number from 58 to 72, and at least 73. T = 62 is split again by the number S of transfers from supplies: at most 20, 21, at least 22. Each of the 19 parts gets the row "objective >= 12571", and HiGHS 1.16.1 finds it infeasible. The bound was proved on two computers with different seeds (`logs/T_*.log` and `logs/summary.txt`: second computer; `logs/first_machine_coverage.txt`: first).

    python run_parts.py 4        # 4 processes, about 40 minutes; needs get_data.py in the main folder

**Checks.** On the first computer, 12 true points of the original model with values from 10700.7 to 12445.3, the best point of that time included, lie in the relaxation with the same objective; on the second computer 4 of 4 further points. With a target below the best point the program does not report infeasibility.

**What is missing:** the relaxation still has plans worth more than 12560 that true flows do not reach.
