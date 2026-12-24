# glider400

**Claimed.** A better feasible point: value -3919914.5621893, largest violation 4.6e-10. No bound is claimed; the listed bound stands.

**The point has no physical meaning.** It uses very long time steps (h = 624 s), where the trapezoidal rule no longer describes a flight. It is valid for the model as written, like the best listed points of glider100 and glider200. The physical optimum is near 1248 (listed: 1247.974318).

## Run

This folder needs the models and points of glider100, glider200 and glider400, because the search starts from the listed points of the two smaller ones.

    python work/check_point.py glider400
    python work/gl.py 400 SEED SECONDS NOISE        # Ipopt from stretched and perturbed starts; writes work/gl_400_SEED.npz
    python work/gl2.py 400 SEED SECONDS             # starts with repeated blocks of time steps
    python work/glw.py 400 work/gl_400_1.npz        # Newton steps in 40-digit arithmetic; writes work/sol/glider400.sol

Logs: `runs/gl_400_3.log`, `runs/gl_400_5.log`, `runs/glr_400_12.log`, `runs/glr_400_13.log`, `runs/glr_400_14.log`. They print the distance, which is minus the objective value. All starts that converge to the best value give 3919914.562.

## What is not proved

- That the point is optimal. It is a local optimum found from many starts.
