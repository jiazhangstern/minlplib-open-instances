# mpbp_34: upper bound 5060 (class: solver), best point 4960.993950

**Not closed** (relative gap 2.0e-2).

**Relaxation** (`programs/cls.py`, function `buildc`, option `ph`). Linear mixed-integer model:
- amounts in the tanks and on every transfer, one on/off variable per transfer, no filling and emptying of a tank in the same period, supplies, demands, minimum and maximum transfer size;
- one quality, carried as "amount times quality" of every content and every outflow with exact balances. Proportional mixing is replaced by an on/off variable "content above / below the customer's limit 0.24277": outflow and content lie on the same side, and the limited customer is served only from below;
- the periods after the last supply are one end stage: no tank changes its quality any more, so only the amount each tank gives to each customer counts;
- a transfer that could take place one period earlier at equal cost must do so, which loses no optimal value;
- every row with quality is widened by 1e-3.

Every feasible point, shifted by this rule, is feasible here with at least its objective value.

**Proof.** One part for each number of transfers up to the last supply from 29 to 36, one for at most 28 and one for at least 37. Each gets the row "objective >= 5060", and HiGHS 1.16.1 finds it infeasible. All ten parts were settled on two computers with different seeds (`logs/T*.log` and `logs/summary.txt`: second computer).

    python run_parts.py 3        # 3 processes, about 12 minutes; needs get_data.py in the main folder

**Check.** `programs/check_ph.py`: true points of the original model must lie in the relaxation with at least their value (first `mkdir -p work/sol runs; cp ../../../solutions/points/mpbp_34.sol work/sol/`):

    QMARGIN=0 MC=0 SEC=50 python programs/check_ph.py 34 "mL" 6 41

Six points with values from 3807.3 to 4907.8 (the best point known when the proof was made): none left out.
