"""interval certificate for ngone, and tests of every cut on random feasible polygons"""
import sys,time; sys.path[:0]=['work','.']
import mpmath; from ng5 import *; from show import *; import json
iv=mpmath.iv; iv.prec=100; I_=lambda x:iv.mpf(x)
m=int(sys.argv[1]) if len(sys.argv)>1 else 80; s,rho,eta,val=bound(m); y=np.maximum(0,np.array(s.H.getSolution().row_dual)); assert (np.array(s.H.getSolution().row_dual)>-1e-9).all()
pi=iv.pi; h=pi/(2*m)
def atan(x):      # interval arctangent from the monotone point function with outward rounding
    mpmath.mp.prec=160; e=mpmath.mpf(2)**-120; lo=mpmath.atan(mpmath.mpf(x.a))-e; up=mpmath.atan(mpmath.mpf(x.b))+e; return iv.mpf([lo,up])
def B(q,i):       # average over cell i of 1/(1-a sin), a=q/2
    a=q/2; w=iv.sqrt(1-a*a); F=lambda f:2/w*atan((iv.sin(f/2)/iv.cos(f/2)-a)/w); return (F(h*(i+1))-F(h*i))/h
col=[iv.mpf(0)]*(m+1); tot=iv.mpf(0); used=0
for (tag,ix,v,b),w in zip(s.rows,y):
    if w<=1e-14: continue
    used+=1; w=I_(float(w)); kind,i,j,q=tag
    if kind=='h': col[i]+=w; col[m]-=w*(iv.cos(h*i)/iv.sin(h*i)-iv.cos(h*(i+1))/iv.sin(h*(i+1)))/h
    elif kind=='p': q=I_(q); c=iv.cos(h*(j-i)); col[i]+=w*(1-q*c/2); col[j]+=w*(1-c/q/2); tot+=w/4
    else: q=I_(q); assert q.b<2; Bi=B(q,i); Ai=(1-1/q**2)*Bi+1/q**2; col[i]+=w; col[m]+=w*Ai; tot+=w*Bi/4
bd=tot
for i in range(m): d=h/4-col[i]; bd+=I_(max(0.,float(mpmath.mpf(d.b))*(1+1e-12)))/4
d=-col[m]; bd+=I_(max(0.,float(mpmath.mpf(d.b))*(1+1e-12)))/4
print('interval certificate: objective >= -%s'%mpmath.nstr(mpmath.mpf(bd.b),12),'cuts used',used,'LP value',val)
P=read('ngone'); D=json.load(open('work/ng.json')); ch=D['chain']; mate={int(k):v for k,v in D['mate'].items()}; assert P.ub[ch[-1]]==0 and D['origin'] not in ch
def cellrho(V):   # averages of r^2 of conv(V+origin) over the cells
    from scipy.spatial import ConvexHull
    W=np.vstack([V,[0,0]]); W=W[ConvexHull(W).vertices]; ph=(s.lo[:,None]+s.h*(GX+1)/2).ravel(); u=np.stack([np.cos(ph),np.sin(ph)],1); r=np.zeros(len(ph)); a=W; b=np.roll(W,-1,0)
    # farthest intersection of the ray with an edge
    for p,q in zip(a,b):
        e=q-p; den=u[:,0]*e[1]-u[:,1]*e[0]; ok=abs(den)>1e-15; t=np.where(ok,(p[0]*e[1]-p[1]*e[0])/np.where(ok,den,1),0); z=np.where(ok,(p[0]*u[:,1]-p[1]*u[:,0])/np.where(ok,den,1),-1); g=(z>=-1e-12)&(z<=1+1e-12); r=np.where(g,np.maximum(r,t),r)
    return ((r*r).reshape(m,-1)*GW).sum(1)/2
def test(V,Y):
    q=np.r_[cellrho(V),Y*Y]; return max(sum(c*q[i] for i,c in zip(ix,v))-b for t_,ix,v,b in s.rows),q[:m].sum()*s.h/4
x=solx(P,list(readsol('ngone').values())[0]); V=np.array([[x[c],x[mate[c]]] for c in ch]); area=sum(V[k,0]*V[k+1,1]-V[k+1,0]*V[k,1] for k in range(98))/4; print('listed point: objective',objective(P,x),'area form',-area,'largest cut violation %.2e, hull value %.8f'%test(V,V[-1,1]))
rng=np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 0); worst=-9; bv=0; t0=time.time(); N=0
while time.time()-t0<20:
    k=rng.integers(3,40); a=np.sort(rng.uniform(0,np.pi/2,k)); a[-1]=np.pi/2; r=rng.uniform(.6,1,k)**rng.uniform(0,1); V=np.stack([r*np.cos(a),r*np.sin(a)],1); V[-1,0]=0; V[:,1]=np.maximum.accumulate(V[:,1]); g=np.maximum((V**2).sum(1),0); G=(V**2).sum(1)[:,None]+(V**2).sum(1)-V@V.T; V=V/np.sqrt(4*G.max()); w,v=test(V,V[-1,1]); worst=max(worst,w); bv=max(bv,v); N+=1
print('random feasible polygons',N,'largest cut violation %.2e'%worst,'largest value %.6f'%bv)
