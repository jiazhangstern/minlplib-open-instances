# mpbp_36: 66 parts first solved with a modified mpc.py

From 11:47:36 to 12:35:08 on 24 December 2026, `work/mpc.py` in the working folder was not the packaged file (sha256 e147d552...). It had an extra option `tgt=V`, meant for other instances.

- `mpc_1147_1235.py`: the modified file (sha256 13acf662bb5e9b9b2c8cc582488baedc7cbf8ec2de8475a2247d08e5d7a7a844)
- `difference.txt`: output of `diff work/mpc.py mpc_1147_1235.py`; applying it to the packaged file with `patch` gives the modified file exactly
- `parts.json`: the 66 parts of mpbp_36 that started in this period (from the creation times of the logs)

The option has no effect unless it is given: without it, `o_=max([o_])` keeps its value and `st_` equals `o_`. No log contains `tgt=`. All the same, the 66 parts were repeated with the packaged file, and only those logs count; they are in `../wide_36/`.

**Result:** all 66 repeats agree with the first runs in status, bound, root bound, node count and number of variables (65 infeasible, 1 optimal).

- `first_runs/`: the 66 replaced logs
- `comparison.log`: one line per part
