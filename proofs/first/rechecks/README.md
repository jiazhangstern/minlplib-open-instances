# Repeats of closures that rest on SCIP

SCIP 10.0.2 returned a false "infeasible" on one part of `mpbp_07`. Closures of the first session that rest on SCIP for models with nonlinear equations were therefore solved again. Every nonlinear row was loosened by 1e-6 (relative to the side of the row, at least absolute), and another random seed was used. The loosened model contains the original one, so its bounds stay valid. The `mpbp` instances were repeated separately, see `proofs/second/mpbp`.

| instance | result of the repeat | log |
|---|---|---|
| ex1233 | confirmed, gap 1.9e-6 | `scipw_ex1233_long.log` |
| pooling_digabel16 | confirmed twice, gaps 2.4e-6 and (loosened by 1e-5) 4.7e-6 | `scipw_pooling_digabel16_*.log` |
| waternd_blacksburg | confirmed with two seeds: nothing below 118250.9 | `recheck_blacksburg_11.log`, `_12.log` |
| kall_circlespolygons_c1p5a | confirmed, all 36 slabs infeasible | `recheck_poly.log` |
| multiplants_mtg1b | confirmed, maximum of profit - F*T at most -17.80 | `recheck_mtg1b.log` |
| pindyck | confirmed: price ranges wider, concavity proof still holds (1305 pieces) | `recheck_pindob.log`, `recheck_pindprove.log` |
| gasprod_sarawak16 | confirmed, gap 1.0e-7 | `recheck_gas16.log` |
| gasprod_sarawak81 | confirmed, gap 1.5e-6 | `recheck_gas81.log` |
| waterund01 | **not confirmed**: gap 1.33e-4 after 3000 s and 1.35e-4 after 12,000 s. The instance is not counted as closed | `scipw_waterund01_1e-6_3000_3.log`, `scipw_waterund01_long.log` |

A repeat uses the same solver version and the same programs. It guards against a seed-dependent error of the solver, not against an error in the reformulation.

## Run

`scipw.py` and `gasdec.py` are in `programs/`. For all programs except `scipw.py`, the loosening is done by `widen_sitecustomize.py`: save it as `wd/sitecustomize.py` in `programs/` and set `WIDEN`. Copy the `recheck_*.py` files into `programs/` first.

    cd programs
    python scipw.py ex1233 1e-6 1500 5                                              # name, loosening, seconds, seed
    PYTHONPATH=wd:. WIDEN=1e-6 python wbs.py 118250.9 110 11                         # waternd_blacksburg
    PYTHONPATH=wd:. WIDEN=1e-6 python gasdec.py gasprod_sarawak81 4 12000
    PYTHONPATH=wd:. WIDEN=1e-6 python recheck_poly.py 2 20000                        # kall_circlespolygons_c1p5a
    PYTHONPATH=wd:. WIDEN=1e-6 python recheck_mtg.py multiplants_mtg1b 5000
    PYTHONPATH=wd:. WIDEN=1e-6 python recheck_pindob.py 2 14 4 && python recheck_pindprove.py 900
