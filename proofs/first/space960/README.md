# space960: lower bound 7,555,000 (class: floating point), best point 7,770,000

**Not closed** (gap 2.8%). The library lists the lower bound 6,624,060.8.

## Argument
960 members with whole areas a from 1 to 10 (each unit costs 5000), 737 displacements u with |u| <= 15, strains s = W u in [-12.5, 25], forces f_e = a_e s_e, equilibrium Q f = F, and Q = .025 W' (checked to 7e-12).

1. Energy: F.u = .025 sum f_e s_e = .025 sum a_e s_e^2. With y_e = a_e s_e^2 this is a linear row, so the relaxation sees the stiffness of the structure.
2. For every member, 10s - f = (10-a)s and f - s = (a-1)s give 9y >= (10s-f)^2/(10-a) + 10(f-s)^2/(a-1). This is entered as tangents (12,618 rows), together with the four McCormick rows of f = a s.
3. The linear program has the value 1510.351 units. The cost is a whole number of units, so at least 1511 units. `verify.py` evaluates the bound directly from the multipliers (`cert.npz`) without a solver. The distance to 1510 is .35, far above the rounding errors.

## Commands
Python with numpy, scipy, pandas and highspy; `get_data.py` in the main folder fetches the models.

    python readmodel.py          # checks every row of the model, writes sp.npz and one real design
    python verify.py sp.npz .    # the bound, compared with the real design
    python own.py                # second program for the bound
    python bound.py              # makes cert.npz again (1.5 minutes)

## Checks
- `verify.py` and `own.py` give the same value, on data rebuilt from the original model on a second computer.
- The weighted value of six real designs (1554 to 1560 units, `logs/verify.txt`) lies between the bound and their cost.
- 200 disturbed sets of multipliers give smaller bounds.
