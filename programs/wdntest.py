"""soundness: random real designs (heads, structure T, flows from balance) must never cost less than the LP bound of any box containing them"""
import sys; sys.argv=['x']
from wdntree import *
rng=np.random.default_rng(5); TR=trees(); L=LP(); mn=np.array([P.lb[v+N0] for v in nodes]); n=0; worst=1e9; t0=time.time(); tried=0; Ad=np.zeros((8,E))
for e,(a,c) in enumerate(ed): Ad[a,e]=1; Ad[c,e]=-1      # outflow-inflow
X0=solx(P,readsol('water')['water.p3.sol']); h0=np.array([X0[v+N0] for v in nodes])
while time.time()-t0<50:
    tried+=1; T,mode=TR[rng.integers(len(TR))] if tried%3 else ((0,1,4,5,6,9,11),'cap')
    h=mn+rng.exponential([12,14,1,1,1,1,1,1])*rng.choice([.3,1.,2.]); 
    if h[:2].max()>60: continue
    D=np.array([h[a]-h[c] for a,c in ed]); q=np.sign(D)*np.sqrt(abs(D)/Kmax)
    # tree flows: solve balance; unknown tree flows (+ s1,s2)
    un=[e for e in T]; c=comps(T); M=np.zeros((8,len(un)+2)); rh=np.zeros(8)
    for i in range(8): rh[i]=dem[i] if i>1 else 0.
    for j,e in enumerate(un): M[:,j]=-Ad[:,e]
    M[0,-2]=1; M[1,-1]=1; oth=[e for e in range(E) if e not in T]; r=rh+Ad[:,oth]@q[oth]
    if mode!='both':
        s1=2.5 if mode=='cap' else 0.; r=r-M[:,-2]*s1; y=np.linalg.solve(np.delete(M,-2,axis=1),r); qs=y[:-1]; s=(s1,y[-1])
    else: y=np.linalg.solve(M,r); qs=y[:-2]; s=(y[-2],y[-1])
    q[un]=qs
    if s[0]<0 or s[0]>2.5 or s[1]<0 or s[1]>6 or np.any(q*D<0): continue
    d=(K*q*q/np.maximum(abs(D),1e-300))**(1/ex)
    if np.any(d<.15*(1-1e-9)) or np.any(d>2): continue
    co=(C*np.maximum(d,.15)**be).sum()+10.2*(s[0]*(h[0]-6.5)+s[1]*(h[1]-3.25))+10*(.2*s[0]+.17*s[1]); small=np.sqrt((60-8.76)/Kmax); bx=boxes(T,mode,REG[0],small); assert bx is not None; l,u=bx; pt=np.concatenate([q,s,h[:2]]); assert np.all(pt>=l-1e-9) and np.all(pt<=u+1e-9),(T,mode,pt-l,u-pt)
    f=rng.uniform(0,1,(2,18))**rng.choice([1,3,8]); l2=pt-(pt-l)*f[0]; u2=pt+(u-pt)*f[1]
    for rep in (0,1):     # keep the convention: box either one-signed or straddling
        v,x,cu=L.solve(l2,u2,[],1e9,tree=set(T)); worst=min(worst,co-v); n+=1
        if co-v<-1e-4*co: print('VIOLATION',T,mode,co,v); raise SystemExit
        l2,u2=l,u
print('designs',n//2,'boxes',n,'tried',tried,'smallest (cost - bound) %.3e'%worst)
