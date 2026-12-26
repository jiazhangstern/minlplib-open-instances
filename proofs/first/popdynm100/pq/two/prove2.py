"""python pq/two/prove2.py cert/CASE.npz CASE state.json [processes] [seconds] : case A (all links on [0,28/32]) or Bj (link i<j on [0,28/32], link j on [28/32,1], link i>j on [0,1]), theta in [0,1].
Finished pieces (width 1/32) are stored in state.json with the hash of the certificate, so a stopped run continues."""
import sys,json,time,os,hashlib; sys.path[:0]=['pq','pq/two']; from boxw import *
from multiprocessing import get_context
CUT=28; N=32; _b={}
def ranges(case): j=int(case[1:]) if case[0]=='B' else 99; return {st:(0,CUT) if st<j else (CUT,N) if st==j else (0,N) for st in range(1,9)}
def job(a):
    f,st,i,tl=a
    if (f,st) not in _b: _b.clear(); _b[f,st]=Box(f,st)
    b=_b[f,st]; b.cnt=0; rec=[]; r=cover(b,i,i+1,N,tl,rec=rec); r['rec']=rec; r['piece']=i; return r
def verdict(case,R):
    ok=True; R0=ranges(case)
    for st in range(1,9):
        lo,hi=R0[st]; r={x['piece']:x for x in R if x['link']==st and x['proved'] and x['lo']==x['piece']/N and x['hi']==(x['piece']+1)/N}; good=set(r)>=set(range(lo,hi)); ok&=good; bad=[x for x in R if x['link']==st and not x['proved']]
        print('link',st,'on [%d/%d,%d/%d]'%(lo,N,hi,N),'proved' if good else 'NOT proved','pieces',len(r),'boxes',sum(x['boxes'] for x in r.values()),'largest shift %.3f'%max([x['largest_shift'] for x in r.values()]+[0]),'smallest half width %.1e'%min([x['smallest_r'] for x in r.values()]+[1]),'failed at',[(x['piece'],x['bad'][:1],x['seconds']) for x in bad][:4])
    return ok
if __name__=='__main__':
    f,case,sf=sys.argv[1:4]; n=int(sys.argv[4]) if len(sys.argv)>4 else 4; TL=float(sys.argv[5]) if len(sys.argv)>5 else 1e9; t0=time.time(); h=hashlib.sha256(open(f,'rb').read()).hexdigest(); D=json.load(open(sf)) if os.path.exists(sf) else dict(hash=h,R=[]); assert D['hash']==h,'state belongs to another certificate'
    R=[x for x in D['R'] if x['proved']]; done={(x['link'],x['piece']) for x in R}; J=[(f,st,i,20000) for st,(lo,hi) in ranges(case).items() for i in range(lo,hi)[::-1] if (st,i) not in done]
    if len(sys.argv)>6: J=[J_ for J_ in J if J_[2] in eval(sys.argv[6])]
    with get_context('spawn').Pool(n) as W:
        for x in W.imap_unordered(job,J):
            R.append(x); json.dump(dict(hash=h,R=R),open(sf+'.tmp','w')); os.replace(sf+'.tmp',sf)
            if not x['proved']: print('open: link',x['link'],'piece',x['piece'],x['bad'][:1],x['seconds'],flush=True)
            if time.time()-t0>TL: W.terminate(); break
    ok=verdict(case,R); print('CASE',case,'PROVED: v = %r, bound %.6f'%(float(np.load(f)['v']),1e5*float(np.load(f)['v'])) if ok else 'not complete','%.0fs'%(time.time()-t0))
