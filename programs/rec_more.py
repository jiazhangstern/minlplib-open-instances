from ledger import *; import glob
T0=table().set_index('name')
for f in ['autocorr/q2.log','autocorr/q3.log']:
    if os.path.exists(f):
        for l in open(f):
            m=re.match(r'(autocorr_\S+)\.txt N=\d+ w=\d+ min=(-?\d+)',l)
            if m: assert abs(T0.primalbound[m[1]]-int(m[2]))<1e-6; rec(m[1],int(m[2]),'exact','integer dynamic programming / exhaustive enumeration over spins',optimal=True)
for f in glob.glob('runs/acopf*.log'):
    for l in open(f):
        m=re.match(r'(acopf_\S+) .*CHECKED bound (\S+) listed',l)
        if m: rec(m[1],float(m[2]),'numeric','SOC relaxation; bound re-evaluated from multipliers, valid for any multipliers')
