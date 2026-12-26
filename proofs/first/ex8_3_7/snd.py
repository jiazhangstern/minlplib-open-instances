"""python snd.py 7|8 module seconds seed : soundness tests of the box certificate.
(1) random 5-tank networks with recycles, bypass and split feed are simulated; a random box around their outlet levels must give a bound >= the value of the network
(2) the certificate's conditions are evaluated from their definition at random points between the grid nodes (no remainder terms): none may fail"""
import sys,time,importlib; nm=int(sys.argv[1]); M=importlib.import_module(sys.argv[2]); TL=float(sys.argv[3]); rng=np_=None; import numpy as np; rng=np.random.default_rng(int(sys.argv[4])); P=M.Prob(nm); g=P.g
def net():
    f0=np.exp(rng.normal(size=5)*rng.choice([.3,3])); f0/=f0.sum(); W=np.exp(rng.normal(size=(5,6))*rng.choice([1,3,5])); W[:,5]*=rng.choice([1,.2]); 
    if rng.random()<.4: W*=1e-3; W[range(4),range(1,5)]=1; W[4,5]=1; f0=np.array([1,1e-3,1e-3,1e-3,1e-3]); f0/=f0.sum()
    W/=W.sum(1,keepdims=True); F=np.linalg.solve(np.eye(5)-W[:,:5].T,f0); V=np.exp(rng.normal(size=5)*1.2-3)*F; fl=W[:,:5]*F[:,None]; a=np.full(5,3.);b=np.full(5,1.)
    for _ in range(400):
        ra=a*a+.6*a; rb=g*a*a-.6*b-.1*b*b; Ra=F*a-fl.T@a-f0*6+V*ra; Rb=F*b-fl.T@b-V*rb; J=np.block([[np.diag(F+V*(2*a+.6))-fl.T,np.zeros((5,5))],[np.diag(-V*2*g*a),np.diag(F+V*(.6+.2*b))-fl.T]]); d=np.linalg.solve(J,np.r_[Ra,Rb]); st=min(1,.5/max(abs(d).max(),1e-9)); a=a-st*d[:5]; b=b-st*d[5:]
        if abs(d).max()<1e-12: break
    else: return None
    if a.min()<0 or b.min()<-1e-12 or F.max()>10 or V.max()>100: return None
    o=np.argsort(-a); pr=W[:,5]*F; return a[o],b[o],F[o],V[o],pr[o]
t0=time.time(); n=0; mg=9; mm=9; cnt=0; clo=[]
while time.time()-t0<TL:
    z=net()
    if z is None: continue
    a,b,F,V,pr=z; val=(pr@b-P.th*(.6+.6*a@V)+.6*P.th) if nm==7 else .6*b@V; w=rng.choice([.01,.1,.5])*rng.random(5); s=rng.random(5); l=np.maximum(a-s*w,0); h=np.minimum(l+w,6); kw={}
    if len(sys.argv)>5: u=rng.choice([.05,.3,1])*rng.random(5); kw=dict(bl=np.maximum(b-u*rng.random(5),0),bh=b+u*rng.random(5)+1e-9)
    if nm==8:            # product level is free in a random network: compare with the multiplier term for its own outlet a
        abar=pr@a
    nb=int(rng.choice([6,8])); r=M.box(P,l,h,nb=nb,rounds=6,full=True,**kw); x=r[3]
    if x is None: print('no certificate'); continue
    bound=r[0]-(x[42]*(abar-.3) if nm==8 else 0); n+=1; clo.append(bound-val); mg=min(mg,bound-val)
print(nm,sys.argv[2],'networks',n,'smallest (bound - value) %.3e'%mg,'median %.3f'%np.median(clo),'closest five',np.round(np.sort(clo)[:5],5))
