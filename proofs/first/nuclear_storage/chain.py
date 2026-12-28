"""chain.py OUT...: read the PROVED lines of verify.py (files) and put the bands together: prints the bound that holds for all k_T"""
import sys,re; from fractions import Fraction as F; b=[]
for f in sys.argv[1:]:
    for l in open(f):
        m=re.match(r'PROVED \(interval arithmetic\): k_T <= ([\d.]+)\s+(?:or k_T > ([\d.]+) )?for \[([^\]]*)\]',l)
        if m: b.append((F(m[1]),F(m[2]) if m[2] else None,m[3]))
best=None; used=[]
for lo,hi,nm in sorted(b,key=lambda v:-v[0]):
    if hi is None: best=lo if best is None else min(best,lo); used.append((float(lo),None))
    elif best is not None and best<=hi: used.append((float(lo),float(hi))) if lo<best else 0; best=min(best,lo)
    else: print('GAP: band up to',float(hi),'does not reach',None if best is None else float(best))
print('k_T <=',None if best is None else float(best),'chain',used,'for',b[0][2] if len({v[2] for v in b})==1 else sorted({v[2] for v in b}))
