# waterund32: lower bound by branch and bound on the tracer form

**Relaxation.** Total water network in origin ("tracer") form, as for the published `waterund27`, `28`, `36`: every unit outlet is a mix of fresh waters and loads; products are replaced by McCormick rows over the ranges in the model file.

**Proof.** Pieces are made by halving ranges of flows, concentrations and shares. Every last piece has multipliers that contradict "cost <= limit". `z/chkp.py` replays all of it in exact rational arithmetic without a solver: root box, both halves of every split, every step, no piece left.

**Result: no solution below 621.08** (best bound in a journal 584.52, Castro 2023; a web article of November 2026 claims a gap of 0.36% without a certificate; best point 638.7168; gap 2.8%; not closed). 1731 pieces, 866 of them last pieces, 902 steps. Replay `logs/chkp32.log`. Control `logs/chkp32_control.log`: with the limit 621.2 the same certificate is refused.

Evidence class: floating point, because the model data and starting limits are read in double precision and the relaxation is built by a program. The replay itself is exact. It was repeated on a second computer (`logs/second_machine/`: replay, control with the limit 621.2, 172 further random points).

**Checks.** `z/randchk2.py`: 91 random feasible points of the original model, none violates a row (worst 9.7e-16) or a range. The best point 638.7168 lies above the limit.

**Commands** (from this folder; `get_data.py` in the main folder fetches the models):

    mkdir -p runs/w2
    python unpack32.py cert runs/w2/pc_waterund32_final.pkl
    PYTHONPATH=.:z python z/chkp.py runs/w2/pc_waterund32_final.pkl 4                        # 3 minutes, must end with PROVED
    PYTHONPATH=.:z python -W ignore z/randchk2.py waterund32 400 1 90

How it was made (about 9 hours on 2 to 4 processors): `mk32.py` writes the start file, `z/pwq.py` splits the piece with the lowest bound (target: the best point), `fin32.py` lowers the limit below all open pieces, `z/pwq.py` closes each of them with one LP, `pack32.py` stores the multipliers in single precision and raises the limit to 621.08; the replay decides whether they still prove it.

    export PYTHONPATH=.:z TLI=60 K=6
    FAC=-9.9e-5 python mk32.py waterund32 _e; FAC=-9.9e-5 python z/pwq.py waterund32 80000 4 _e
    FAC=-0.027863294605 python fin32.py _e _g; FAC=-0.027863294605 python z/pwq.py waterund32 80000 4 _g
    python pack32.py _g 621.08 cert 6

`z/pwq.py` is `z/pw.py` with three changes: trial LPs with only the product rows that matter, gains measured against the same small LP, and an elastic LP for empty pieces (the interior point method diverges on them). `z/pw.py` needs `TLI=60` on this instance: its default limit of 6 seconds for a trial LP makes the choice of splits blind.

**Outlook.** The bound of the lowest piece grew by about 2.5 for every doubling of the pieces near the end, so this branching alone will not close the instance.
