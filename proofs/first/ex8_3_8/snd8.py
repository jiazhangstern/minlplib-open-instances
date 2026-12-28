"""python snd8.py seconds seed : random networks of five tanks (recycles, bypass, split feed) for ex8_3_8, volumes scaled until the product has a=0.3; the bound of a box around their levels (and outlets b) must be at least their value .6 sum b V.
(snd.py is for ex8_3_7: its term for the product condition has the wrong sign for ex8_3_8.)"""
import sys,time; import numpy as np, boxb as M; TL=float(sys.argv[1]); rng=np.random.default_rng(int(sys.argv[2])); P=M.Prob(8)
def solve(F,fl,f0,V):
    a=np.full(5,3.);b=np.full(5,1.)
    for _ in range(400):
        Ra=F*a-fl.T@a-f0*6+V*(a*a+.6*a); Rb=F*b-fl.T@b-V*(a*a-.6*b-.1*b*b); J=np.block([[np.diag(F+V*(2*a+.6))-fl.T,np.zeros((5,5))],[np.diag(-V*2*a),np.diag(F+V*(.6+.2*b))-fl.T]]); d=np.linalg.solve(J,np.r_[Ra,Rb]); st=min(1,.5/max(abs(d).max(),1e-9)); a=a-st*d[:5]; b=b-st*d[5:]
        if abs(d).max()<1e-12: return a,b
def net():
    f0=np.exp(rng.normal(size=5)*rng.choice([.3,3])); f0/=f0.sum(); W=np.exp(rng.normal(size=(5,6))*rng.choice([1,3,5])); W[:,5]*=rng.choice([1,.2]); ser=rng.random()<.6
    if ser: W*=10**rng.uniform(-4,-1); W[range(4),range(1,5)]=1; W[4,5]=1; f0=np.array([1,1e-3,1e-3,1e-3,1e-3]); f0/=f0.sum()
    W/=W.sum(1,keepdims=True); F=np.linalg.solve(np.eye(5)-W[:,:5].T,f0); V=np.exp(rng.normal(size=5)*1.2)*F*(10**np.linspace(-1.5,rng.uniform(-1,2),5) if ser else 1); fl=W[:,:5]*F[:,None]; pr=W[:,5]*F; lo,hi=-8.,6.; g=lambda s:solve(F,fl,f0,V*np.exp(s)); z=g(hi)
    if z is None or pr@z[0]>.3: return
    for _ in range(60):
        m=(lo+hi)/2; z=g(m)
        if z is None: return
        if pr@z[0]>.3: lo=m
        else: hi=m
    z=g(hi); V=V*np.exp(hi)
    if z is None: return
    a,b=z
    if a.min()<0 or b.min()<-1e-12 or F.max()>10 or V.max()>100 or abs(pr@a-.3)>1e-9: return
    o=np.argsort(-a); return a[o],b[o],.6*b@V
t0=time.time(); R=[]; ph=9.
while time.time()-t0<TL:
    z=net()
    if z is None: continue
    a,b,val=z; ph=min(ph,min(P.bmax(x)-y for x,y in zip(a,b))); w=rng.choice([.002,.02,.2])*rng.random(5)*np.maximum(a,.02); s=rng.random(5); l=np.maximum(a-s*w,0); h=np.minimum(l+w,6); kw={}
    if rng.random()<.6: u=rng.choice([.05,.3,1])*rng.random(5); kw=dict(bl=np.maximum(b-u*rng.random(5),0),bh=b+u*rng.random(5)+1e-9)
    r=M.box(P,l,h,nb=int(rng.choice([8,12,18])),rounds=25,full=True,**kw)
    if r[3] is not None: R.append((r[0]-val,val))
R=np.array(R); print('networks with product a=0.3:',len(R),'values up to %.4f'%R[:,1].max(),'smallest bound - value %.3e'%R[:,0].min(),'median %.3f'%np.median(R[:,0]),'closest five',np.sort(R[:,0])[:5].round(4),'smallest distance to the limit curve %.1e'%ph,'PASS' if R[:,0].min()>=-1e-7 else 'FAILED')
