# ex8_6_1: lower bound -30.877643

Ten atoms in space, energy = sum over the 45 pairs of V(distance); Lennard-Jones, V(r) = r^-12 - 2 r^-6.
Best known point -28.42253189 (library). Earlier bound -38.136. **Not closed**: relative gap 0.0864. Evidence: rigorous (interval arithmetic), see the assumptions below.

## Argument
Let phi_l(r) be fixed vectors of functions of a distance and F_l = H_l H_l' (l = 0..6). For every atom i and every l,
sum over j,k != i of phi_l(r_ij)' F_l phi_l(r_ik) P_l(cos angle jik) >= 0 (j = k included), because P_l(x.y) is a positive semidefinite kernel on the sphere. For a_s >= 0 also sum over all j,k of a_s exp(-|x_j-x_k|^2/(2 s^2)) >= 0.
Added up and spread over the 120 triples (pair terms divided by 8, constants by 120) this is sum over triples of G(T) >= 0.
If [V(a)+V(b)+V(c)]/8 - G(a,b,c) >= c for every triangle, then energy >= 120 c. The box on the coordinates is not used.

`prove.cpp` proves the inequality for all triangles a <= b <= c, degenerate ones included: a crude bound for a < 0.4 (V falls there and beats the largest value of G); b, c >= 9 with the functions of b and c replaced by intervals that include their limits; the rest by branch and bound in (a, b, cosine).

## Files and commands
    g++ -O2 -ffp-contract=off -std=c++17 -frounding-math -o prove prove.cpp
    ./prove cert_a.txt 2e-5 500 1      # the bound, checks/prove_a.txt, about 25 s
    ./prove cert_b.txt 2e-5 500 2      # second certificate from an independent search (other seed, other length scale), checks/prove_b.txt
    ./prove cert_a.txt -0.021 100       # control: a target above the best known energy, refused, checks/control.txt
    python check.py cert_a.txt ex8_6_1.nl POINT.sol -30.877643 1    # POINT.sol: the best point of the library (ex8_6_1.p2.sol); needs nl.py from proofs/first/densitymod and the model files
`search.py` found the certificates (clarabel, floating point; its output is not trusted). `check.py` is a separate program in numpy: model file against pair energy, the semidefinite sums and the sum of triangle slacks for good, disturbed and random clusters, 60000 random triangles.

## Assumptions and history
- The C library's exp is correct to 1e-14 relative (upward rounding mode); compiler respects the rounding mode (-frounding-math).
- The first version of `prove.cpp` had an error: a cell whose enclosure was infinite was tested only through its second derivatives, which were set to 0, so it could be accepted. Fixed (all entries must be finite); both certificates here were proved with the fixed version. The self test (last argument) compares cell bounds with 1.2 million point values.
- The method levels off: relaxed value -30.87499, almost the same with higher degrees, so closing needs relations between four or more atoms.
