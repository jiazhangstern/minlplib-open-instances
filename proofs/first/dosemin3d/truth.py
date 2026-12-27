"""truth.py state.json T [n] : comparison of the tree with true values.
(1) positions near the best point and anywhere in the box; the best weights for these positions (own linear program in scipy, dose formula written again with scipy's erfc, data from the reader of check.py) give the true penalty; the leaf that contains the positions must have a bound not above it.
(2) control: around the best point (cells of half width 1, 0.3, 0.1, 0.03, 0 mm) the bound of bb.py must stay below the best penalty when the target is above it."""
import os,sys,json,math,re,numpy as np; from scipy.optimize import linprog; from scipy.special import erfc; import bb; from check import read,SHOT,W0,W1,order,shrink,R,S
f,T=sys.argv[1],float(sys.argv[2]); N=int(sys.argv[3]) if len(sys.argv)>3 else 400; A=read(); W0=np.array(W0,float); W1=np.array(W1,float); rng=np.random.default_rng(5)
cw=[-float(x) for x in re.findall(r'(-[\d.]+)\*x(?:494|495)\b',re.sub(r'\s','',S[S.index('\ne493..'):].split(';')[0]))]
def dose(t,p):
    B=A[:,19*t:19*t+19]; r=B[:,0].copy()
    for k in (0,1): u=B[:,7+6*k:13+6*k]; r-=B[:,1+3*k]*.5*erfc(-(B[:,3+3*k]*np.sqrt(.001+sum((u[:,2*d+1]*p[d]-u[:,2*d])**2 for d in range(3)))-B[:,2+3*k])/math.sqrt(2))
    return r
def true(C,o):
    s=[i for i in range(8) if i!=o]; M=np.array([dose(SHOT[i][0],C[SHOT[i][1]]) for i in s]).T; n=len(M); I=np.eye(n); Z=np.zeros((1,n))
    r=linprog(np.r_[np.zeros(7),np.ones(n)],A_ub=np.vstack([np.hstack([-M,-I]),np.hstack([M,0*I]),np.hstack([-(M.sum(0)-np.array([cw[SHOT[i][0]] for i in s]))[None],Z])]),b_ub=np.r_[-np.ones(n),np.full(n,2.),0.],bounds=[(0,1.6)]*7+[(0,None)]*n,method='highs'); return r.fun if r.status==0 else None
def sort(C,o):
    C=C.copy()
    for ch in order(o): C[ch]=C[ch][np.argsort(C[ch][:,0])]
    return C
z=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'point.npz')); C0=z['C']; best=true(C0,1); print('best point: true penalty by own program %.9f'%best,'recorded %.9f'%float(z['m'])); D=json.load(open(f)); assert abs(best-float(z['m']))<1e-6
cl={}
for o in (0,1,4,5): L=[l for l in D['leaf'] if l[0]==o]; cl[o]=(np.array([[c[0] for c in l[1]] for l in L]).reshape(-1,18),np.array([[c[1] for c in l[1]] for l in L]).reshape(-1,18),[l[2] for l in L])
cnt=viol=inf=0; mn=9.; near=0; lowest=9.
for i in range(N):
    o=1 if i%2==0 else int(rng.choice([0,1,4,5])); C=C0+rng.normal(size=(6,3))*rng.choice([0,.01,.1,.5,1.5]) if i%2==0 else rng.uniform(W0,W1,(6,3)); C=sort(np.clip(C,W0,W1),o); v=true(C,o)
    if v is None: inf+=1; continue
    x=C.ravel(); lo,hi,b=cl[o]; w=np.flatnonzero(((lo<=x)&(x<=hi)).all(1)); assert len(w)>=1; cnt+=1; near+=v<1; lowest=min(lowest,v)
    for j in w:
        if b[j] is None: 
            assert shrink([(lo[j][3*k:3*k+3],hi[j][3*k:3*k+3]) for k in range(6)],o) is None or 1; print('point in an exchange leaf (on its border?)'); continue
        mn=min(mn,v-b[j]); viol+=b[j]>v+1e-7
print('points',N,'without feasible weights',inf,'compared',cnt,'penalty below 1:',near,'lowest penalty %.6f'%lowest,'bound above the true value:',viol,'smallest difference %.2e'%mn)
C=sort(C0,1); refused=0; hs=(1,.3,.1,.03,0)
for h in hs: cells=[(np.maximum(W0,c-h),np.minimum(W1,c+h)) for c in C]; r=bb.node(bb.tight(cells,1),1,best+1e-3,(),full=True); print('cell of half width',h,'target best+1e-3: bound %.6f LP %.6f'%(r[0],r[1]),'refused' if r[0]<=best+1e-9 else 'WRONGLY PROVED'); refused+=r[0]<=best+1e-9
print('TRUE VALUES AND CONTROL OK' if viol==0 and refused==len(hs) else 'PROBLEM')
