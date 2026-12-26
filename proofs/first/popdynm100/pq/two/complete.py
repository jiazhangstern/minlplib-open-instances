"""python pq/two/complete.py dir NE : the nine finished cases together are a proof.  Checks: file hashes, the same v everywhere, symmetric forms, every needed piece present and proved, the boxes cover each piece exactly (fractions), and the cases cover all rates."""
import sys,json,hashlib,itertools,numpy as np; from fractions import Fraction as F
D,NE=sys.argv[1],sys.argv[2]; CUT,N=28,32; vs=set(); ok=True; tot=0
R=lambda c:{s:(0,CUT) if c=='A' or s<int(c[1]) else (CUT,N) if s==int(c[1]) else (0,N) for s in range(1,9)}
def exact(x):
    lo,hi=F(x['piece'],N),F(x['piece']+1,N); B=sorted((F(m)-F(r),F(m)+F(r),F(t)-F(q),F(t)+F(q)) for m,r,t,q in x['rec'])
    if any(a<lo or b>hi or c<0 or d>1 for a,b,c,d in B) or sum((b-a)*(d-c) for a,b,c,d in B)!=hi-lo: return False
    return not any(y[0]<x_[1] and max(x_[2],y[2])<min(x_[3],y[3]) for i,x_ in enumerate(B) for y in itertools.takewhile(lambda y:y[0]<x_[1],B[i+1:]))
Y0=None
for c in ['A']+['B%d'%j for j in range(1,9)]:
    f=f'{D}/{c}.npz'; J=json.load(open(f'boxes/{c}.json')); z=np.load(f); h=hashlib.sha256(open(f,'rb').read()).hexdigest()==J['hash']; vs.add(float(z['v'])); sy=(z['F']==z['F'].transpose(0,2,1)).all() and int(z['NE'])==int(NE); Y0=z['Y'] if Y0 is None else Y0; sy=sy and (z['Y']==Y0).all()
    P={(x['link'],x['piece']):x for x in J['R'] if x['proved'] and not x['bad']}; need={(s,i) for s,(a,b) in R(c).items() for i in range(a,b)}; full=need<=set(P); cv=all(exact(P[k]) for k in need) if full else False; n=sum(P[k]['boxes'] for k in need) if full else 0; tot+=n; ok&=bool(h and sy and full and cv); print(c,'hash',h,'forms and data',bool(sy),'pieces',len(need),'all proved',full,'covered exactly',cv,'boxes',n,flush=True)
raw=np.array([[int(x) for x in l.split()] for l in open(f'runs/popdynm{NE}_data.txt')]); dat=raw.shape==(21,8) and all(abs(F(int(a),10000)-F(float(b)))<=2*F(1,2**53)*abs(F(float(b))) for a,b in zip(raw.ravel(),Y0.ravel())); ok&=bool(dat)
# every pattern of 'above the cut' per stage has its case: the first such stage j gives Bj, none gives A
pat=all(any(all((hi>CUT) if q[s-1] else (lo<CUT) for s,(lo,hi) in R(c).items()) for c in ['A']+['B%d'%j for j in range(1,9)]) for q in itertools.product((0,1),repeat=8)); ok&=pat
print('observations as in the data file up to 2u (the proof allows 2.1u)',bool(dat),'| all 256 patterns have a case',pat,'| v',vs,'| boxes',tot); print('COMPLETE: bound %.6f'%(1e5*vs.pop()) if ok and len(vs)==1 else 'NOT COMPLETE')
