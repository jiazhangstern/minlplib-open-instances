import sys, subprocess, os
from concurrent.futures import ThreadPoolExecutor
from common import *
tl,workers,maxv=float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]); tag=sys.argv[4]
d=opennc(); d=d[d.nvars<=maxv].sort_values('nvars')
def go(n):
    f=f'{ROOT}/runs/scip/{n}.{tag}.json'
    if os.path.exists(f): return
    try: subprocess.run(['nice','-n','10',ROOT+'/.venv/bin/python',ROOT+'/scip_one.py',n,str(tl),tag],timeout=tl*2+60,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired: open(f,'w').write('{"name":"%s","error":"timeout"}'%n)
print(len(d),flush=True)
with ThreadPoolExecutor(workers) as ex: list(ex.map(go,d.name))
