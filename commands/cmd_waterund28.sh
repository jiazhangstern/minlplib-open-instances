# recorded: waterund28.  Run from programs/
# search: root tightening first (z/pc.py, tag _e), then branching from its state
PYTHONPATH=. python -u -W ignore z/pw.py waterund28 60000 5 _w from=_e > runs/w2/pw28_w.log
# exact replay of the stored proof (1.2 GB, attached to release v2026.12.24)
PYTHONPATH=. python -W ignore z/chkp.py runs/w2/pc_waterund28_w.pkl 6 > runs/w2/chkp28_w.log
