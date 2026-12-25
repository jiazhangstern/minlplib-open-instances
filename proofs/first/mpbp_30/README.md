# mpbp_30: upper bound 8290 (class: solver), best point 8216.6070

**Not closed** (relative gap 8.9e-3). The best values published elsewhere are 8331.8982 (bound) and 8162.3218 (point).

**Relaxation** (`programs/cls.py`, function `buildc`, `MC=1`). Linear mixed-integer model:
- amounts in the tanks and on every transfer, one on/off variable per transfer, no filling and emptying of a tank in the same period, supplies, demands, minimum and maximum transfer size;
- both qualities, carried as "amount times quality" of every content and every outflow with exact balances. Proportional mixing is replaced by one on/off variable per customer limit, tank and period (content at or above / at or below the limit; the next outflow lies on the same side, and the side changes only while the tank is filled) and by McCormick rows between neighbouring limits;
- a customer is served only from the side below its limit;
- a transfer that could take place one period earlier at equal cost must do so, which loses no optimal value;
- every row with quality is widened by 1e-3.

Every feasible point, shifted by this rule, is feasible here with the same objective.

**Proof.** One part for each total number of transfers from 40 to 50, one for at most 39 and one for at least 51. Each gets the row "objective >= 8290", and HiGHS 1.16.1 finds it infeasible. All parts were settled on two computers with different seeds (`logs/T*.log` and `logs/summary.txt`: second computer; the first one split the part with 45 transfers once more).

    python run_parts.py 3        # 3 processes, about 40 minutes; needs get_data.py in the main folder

**Check.** `programs/check_relax.py`: true points of the original model must lie in the relaxation with the same value (first `mkdir -p work/sol runs; cp ../../../solutions/points/mpbp_30.sol work/sol/`):

    MC=1 SEC=50 python programs/check_relax.py 30 "mL;mL;/mL;mL;" 4 77 sh

Four points with values from 7657.6 to 8216.6: none left out.
