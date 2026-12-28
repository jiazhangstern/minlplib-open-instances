# glider100, glider200 and glider400: upper bounds on the distance

The files minimise -x_N (metres).

| instance | best point (km) | target (km) | largest bound of the pieces (km) | relative gap |
|---|---|---|---|---|
| `glider100` | 983.842258 | 983.940642 | 983.935892 | 9.52e-5 |
| `glider200` | 2420.803457 | 2421.045538 | 2421.030214 | 9.37e-5 |
| `glider400` | 3919.914562 | 3920.306554 | 3920.272853 | 9.14e-5 |

All three are closed within a relative gap of 1e-4: every feasible flight stays below the target. The largest bound comes from the coverage check `final2.py`; for `glider100` and `glider200` it is the weaker one of two complete computations (see Checks). No earlier proof known to us. Evidence class: interval arithmetic with outward rounding and ball arithmetic, own programs.

The bounds are for the models as written. The best points use steps of about 620 s and are artefacts of the coarse trapezoidal rule, not real flights.

## Model
Trapezoidal rule with N equal steps of free length h: x_{k+1}-x_k = (h/2)(vx_k+vx_{k+1}), the same for y and for v with the accelerations; controls c_k in [0, 1.4]; fixed start (0, 1000, 13.23, -1.288) and end height and velocity (900, 13.23, -1.288); x, y, vx >= 0. Objective: largest x_N (the file minimises -x_N). The best points use steps of about 620 s, so the "flight" is an artefact of the rule, but it is the optimum of the instance as stated.

## Proof
Every step length h > 0 is covered by one of the pieces 3 to 6; `final2.py N` puts them together.

1. **Two numbers and one control per step.** With A_k the acceleration at point k, s_k = (2/h) v_k + A_k. The rule for the velocity becomes (2/h) v_{k+1} - A_{k+1} = s_k, so s_k and c_{k+1} give v_{k+1} (a unique solution), and s_{k+1} = (4/h) v_{k+1} - s_k. For h >= 381 the updraft acts on the start point only (x_1 > 2500 m, where it is below 1e-200 m/s; covered by the margins).
2. **Price on the end height and range of the states.** For every lam >= 0: x_N <= max [x_N + lam (y_N - 900)], a sum of one term per step. |s_k| <= R from the energy balance of the rule and y_k >= 0 (`srange.py`); with the smallest possible drag loss of two steps, |s_k|^2 <= R^2 - 2 floor((k-1)/2) BETA (`srange2.py`).
3. **Short steps.** `smallh.py`: x_N below the target for all 0 < h <= 381 (N = 100), 528.5 (N = 200) or 536 (N = 400) (ball arithmetic).
4. **Long steps and large first controls.** `poly/y2.cpp`: no controls c_0, c_1, c_2 give y_1 >= 0, y_2 >= 0, vx_1 >= 0, vx_2 >= 0 for any 640.65 <= h <= 886 (intervals, 0.1 s; the same for every N; the program prints 640.650001 because of upward rounding, and the slices below reach 640.7); `gl11 --hmax 885`: no first step for h >= 885. The same program shows for a slice [A, B] that no first control c_0 >= C0MAX is possible (for example c_0 < 0.08 for 624 <= h <= 642). Items 5 and 6 then look at c_0 <= C0MAX only; `final2.py` runs this check again for every such slice, a little wider than the slice.
5. **Polynomial value functions** (away from the best h). W_k(s) = polynomial of degree 4 or 6 in s, coefficients linear in k between a few knots, even part times h^2, odd part times h. Linear programming with cuts finds the coefficients (numeric, any coefficients are valid); points where the rigorous check finds a larger value go back into the linear program; `poly/pv.cpp` bounds
   max [h (vx + lam vy) + W_k(s_k) - W_{k-1}(s_{k-1})]/h over all v, c, h of the slice by branch and bound in interval arithmetic, at the first and last step of every piece (the maximum is convex in the coefficients, so the steps between are covered), and adds the first step (y_1 >= 0) and the end condition.
6. **Value functions on cells** (near the best h). For a slice [A, B] of the step length `gl11.cpp` computes functions W_n(s, h) (one or two quadratics per cell, cells of a tree in s and h) with
   W_n(s, h) >= max over c of [reward + W_{n+1}(next s, h)]. Every cell is proved by branch and bound in interval arithmetic with outward rounding (s, c and h are all boxes); where the first polynomial fails it is raised by the proved amount. The start is a last branch and bound over c_0 <= C0MAX, c_1 and h with a price mu on y_1 >= 0 (every mu >= 0 is valid; `MU1` is a list of prices, the smallest bound counts). Its value is the RESULT line.
   The numeric tables and the guide (`prep2.py`, the V functions) only choose the polynomials; errors there make the result worse, not wrong.

## Run
Needs a C++17 compiler, numpy, scipy, numba, casadi and python-flint. Run in this folder.
```
c++ -O3 -march=native -frounding-math -std=c++17 -o gl11 gl11.cpp -lpthread
(cd poly; c++ -O3 -march=native -frounding-math -std=c++17 -o pv pv.cpp; c++ -O3 -march=native -frounding-math -std=c++17 -o y2 y2.cpp)
python final2.py 100 4 logs/summary.txt poly     # is every h > 0 covered? Runs everything again except the slices of item 6; the same with 200 and 400
python repeat.py 100 4                           # runs the 19 slices of item 6 again (several hours), or only the named ones:
python repeat.py 100 4 n100_620.60_621.60        # about 5 minutes
python repeat.py 200 4                           # the 9 slices of glider200
python repeat.py 400 4 n400_623.56_623.68        # one of the 9 slices of glider400, one to two hours on 4 processors
```
`repeat.py` first makes a table of 70 MB (N = 100) , 140 MB (N = 200) or 280 MB (N = 400) per slice with `prep2.py` (N = 400: `prep4.py`, `fb4.py`, `lip.py`). The tables only steer the accuracy: `gl11` proves its bound for whatever numbers are in the file, so a repeat can end at a slightly different value, and it counts if that value is below the target. `final2.py` uses only the lines of `logs/summary.txt` marked OK; the lines marked FAILED are earlier attempts whose ranges were later proved with other settings or in smaller parts.

## Checks
- All 19 slices of item 6 for `glider100` and all 9 for `glider200` were proved again on a second computer (other processor and compiler); each gave a value below the target (`checks/second_computer.txt`, `checks/second_computer_200.txt`), and `final2.py` was repeated there with these values (`checks/final_second_computer.txt`, `checks/final_second_computer_200.txt`). The largest repeated value for `glider200` is 2421.030214 km; the first run gave 2421.029307 km.
- For `glider400`, `final2.py` was repeated on the second computer (`checks/final_second_computer_400.txt`): all 21 pieces cover every h > 0. Of the 9 slices of item 6, the three from 623.56 to 623.90, next to the best step length, were proved again there (`checks/second_computer_400.txt`); the two with the largest bounds were also proved again on the first computer with a second setting (names ending in b). The other six slices were computed once.
- In every step of item 6, 20,000 random states and step lengths are drawn; the best single step found numerically never beat W (last number in each W line of the logs, always negative). The best known path at the fixed price lies below the proved value of every slice next to the best step length, so a smaller target would not be "proved".
- Start step of item 6: random first steps with y_1 >= 0 are evaluated with plain formulas; none may exceed the proved number (line `test:` in the later logs).
- Second setting (other grid of the tables, other bonus per step and cell limits) for three slices of `glider100`, three of `glider200` and two of `glider400` next to the best step length: names ending in b in `logs/summary.txt` and `logs/summary_second_setting.txt`; all are below the targets, and the largest for `glider400` is 3920.272970 km.
