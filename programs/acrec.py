import re,sys; from ledger import rec
# records the best CHECKED value per instance found in the given logs, if it beats the ledger
import json
B={}
for f in sys.argv[1:]:
    for l in open(f):
        m=re.search(r'RESULT (\S+) block (\d+).* CHECKED (-?[\d.]+)',l)
        if m and (m[1] not in B or float(m[3])>B[m[1]][0]): B[m[1]]=(float(m[3]),int(m[2]))
for n,(v,b) in B.items():
    old=json.load(open('results/%s.json'%n))['new_dual']
    if v>old+1e-3: r=rec(n,v-1e-3-1e-9*abs(v),'numeric',('second-order cone relaxation' if b==2 else 'semidefinite relaxation on overlapping network pieces of at most %d buses'%b)+'; equality multipliers corrected by weighted least squares, bound re-evaluated from the multipliers, valid for any multipliers (acopf5.py, repair.py)'); print(n,r['new_dual'],r['relgap'],r['closed'])
