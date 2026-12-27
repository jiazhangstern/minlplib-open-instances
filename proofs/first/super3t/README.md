# super3t: efficiency at most 0.84342 (objective >= -0.84342)

The model is a gas and steam power plant with process steam; the file minimises -efficiency, efficiency = x1056 / x1055 (useful output / fuel heat, MW). The published bound -1 is only the limit of a variable; no earlier better bound known to us. Best listed point -0.6859653973, so the instance stays **open** (gap 23 %). Evidence class: floating point. The constants are computed in interval arithmetic, but the energy balance is only tested at random points, for random on/off patterns and not for all of them.

## Proof
c0, c1, ... count the rows of the .nl file from 0; b* are the binaries. n = x203 + x555 + x556 (fuel, kmol/s), Q = x1055 = 802.361 n, a = x537 (air), w = x278 + b511 x621 (steam and water put into the gas turbine), T = x84 (stack temperature in 100 K).

1. **Energy balance.** Every unit of the plant conserves energy, so for every on/off pattern
   x1056 = -50 - 5.00653518892856 a - (74.8772275008101 + 0.02 * 802.361) n + x278 x506 + b511 x621 x622 - x281 x426 - D - IC,
   with the condenser duty D = 7.87303533490899 x1028 and the intercooler loss IC = x596 (x599 - x605).
2. **Flue gas.** x281 times the shares x384..x387 is 20.59 a - 200 n (oxygen), 77.48 a (nitrogen), 1.9 a + 200 n + 100 w (water), 0.03 a + 100 n (carbon dioxide). With the enthalpy formula of the gas (c234) step 1 becomes
   **0.98 Q = x1056 + 50 + a HA(T) + n HF(T) + LW + IC + D**, LW = w (steam enthalpy at T - enthalpy of the injected water).
   `balance.py` checks 1 and the four identities of 2. One pair of enthalpies is equal because c99 and c108 are the same function of the same arguments (x758 = x786).
3. **Losses that cannot be negative.** T >= 2.83 is a variable bound; there HA >= -0.1505 and HF >= -0.642, a <= 21, and LW >= 0. IC >= 0: the outlet of the intercooler is at 2.8815 + x542 <= x597 - 0.1 (c291) and x596 = 0 when it is off.
4. **Condenser.** x1024 >= 0.5 is a variable bound. The steam enters it with a vapour fraction x1014 >= 0.87 (c1271), or superheated (b1001 = 1), then its entropy (c215, c218) and so its enthalpy are at least those of saturated steam. D = x1024 (x1023 - x1027) >= 0.5 * 0.87 * (evaporation enthalpy at x1007 in [0.005, 0.1]) >= 17.68 MW.
5. **Useful output.** x1056 = x1053 + 598.4325774 + (process steam flows times enthalpies) (c238), x1053 <= 310 (c1341). The three demands add up to 2 * 0.6173 + 1.0802 (c555-c558 and one binary of each group is 1). Every process steam enthalpy (x475, x476, x477, x471, x473, x468) is saturated steam, superheated steam with T <= 8.7, a mixture of such steams, or the outlet of a turbine section, which is not above its inlet because the powers x972, x986, x1000 are <= 0. Saturation at p <= 16 MPa is below 6.23, plus at most 2 (x561, x564) in the superheaters; x557, x560 <= 8.7. So each enthalpy is at most the maximum of the steam formula on T <= 8.7, p <= 16, and x1056 <= 396.105 MW.
6. 0.98 Q >= x1056 + 50 - 21 * 0.1505 - 0.642 n + 17.68, and x1056 / Q grows with x1056. With x1056 <= 396.105 the efficiency is at most **0.84341315**.

## Checks
- The balance of step 2 holds at the listed point to 1.2e-10 MW: 498.844 = 349.174 + 50 + 48.657 (stack) + 51.014 (condenser).
- `balance.py`: random feasible on/off patterns, largest relative error below 1e-11 (`checks/balance_seed2.txt`, `checks/balance_seed5.txt`; repeated on a second computer with 90 other patterns, largest error 1.1e-12).
- The same method cannot give a value below 0.6860: the listed point satisfies every inequality used.

## Commands
Run from this folder; needs numpy, mpmath, pyscipopt, `nl.py` from `../densitymod` and the model files (`get_data.py`).
```
python bound.py            # 10 s, prints the bound
python balance.py 400 2    # about 4 min
python balance.py 200 5
```

## What limits the bound
At the listed point the stack loses 48.7 MW and the condenser 51.0 MW; the proof uses -3.7 and 17.7. Numerically the net power of the gas turbine is at most 0.51 Q, so at least 60 MW come from steam, which needs more condensing. A proof with entropy prices for gas and steam through all heat exchangers would be needed for a bound near 0.75.
SCIP with the balance as a linear row reached -0.868 at the root after 155 s (solver); with the balance written with products -0.924 after 373 s.
