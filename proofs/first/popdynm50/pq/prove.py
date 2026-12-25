"""pq/prove.py cert.npz [processes] [boxes.json] : all eight links on [0,1]x[0,1], split over processes; prints one line per link and PROVED only if every piece is covered"""
import sys, json, time; sys.path.insert(0,'pq'); from boxv import *
from multiprocessing import get_context
_b={}
def job(a):
    f,st,i=a
    if (f,st) not in _b: _b.clear(); _b[f,st]=Box(f,st)
    b=_b[f,st]; b.cnt=0; rec=[]; r=cover(b,i,i+1,16,900,rec=rec); r['rec']=rec; return r
if __name__=='__main__':
    f=sys.argv[1]; n=int(sys.argv[2]) if len(sys.argv)>2 else 8; t0=time.time(); 
    with get_context('spawn').Pool(n) as W: R=list(W.imap_unordered(job,[(f,st,i) for st in range(1,9) for i in range(16)],chunksize=2))
    ok=True
    for st in range(1,9):
        r=[x for x in R if x['link']==st]; good=len(r)==16 and all(x['proved'] for x in r) and sorted(x['lo'] for x in r)==[i/16 for i in range(16)]; ok&=good
        print('link',st,'proved' if good else 'NOT proved','pieces',sum(x['proved'] for x in r),'of 16, boxes',sum(x['boxes'] for x in r),'smallest centre eigenvalue %.2e'%min(x['min_centre'] for x in r),'largest shift %.3f'%max(x['largest_shift'] for x in r),'smallest half width %.1e'%min(x['smallest_r'] for x in r),'failed at',[tuple(round(z,6) for z in x['bad'][0]) for x in r if x['bad']][:3])
    if len(sys.argv)>3: json.dump({st:[z for x in R if x['link']==st for z in x['rec']] for st in range(1,9)},open(sys.argv[3],'w'))
    d=np.load(f); print('ALL EIGHT LINKS PROVED: bound %.6f (v=%r)'%(1e5*float(d['v']),float(d['v'])) if ok else 'not proved','%.0fs'%(time.time()-t0))
