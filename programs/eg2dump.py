"""eg2dump.py name eps : binary data for eg2; side rows l<=r<=u become rows ub+rho*(l-r), ub+rho*(r-u), which reach ub exactly where the side row is violated"""
import sys,struct; from eg_bb import *
nm=sys.argv[1]; eps=float(sys.argv[2]); S=setup(nm); P,X,t,I,B,c0,C,A,Q,L,U,lin=S; lo=np.array([P.lb[j] for j in X],float); hi=np.array([P.ub[j] for j in X],float); best=min((value(np.array(solx(P,q))[X],S)[0],i) for i,q in enumerate(readsol(nm).values()) if value(np.array(solx(P,q))[X],S)[1]<=1e-9); xb=np.array(solx(P,list(readsol(nm).values())[best[1]]))[X]; ub=best[0]-eps
rng=np.random.default_rng(0); Z=np.array([[rng.integers(l,h+1) if i else rng.uniform(l,h) for l,h,i in zip(lo,hi,I)] for _ in range(3000)]); val=lambda k:c0[k]+Z@lin[k]+(np.exp(-(A[k][None]*(Z[:,None,:]-Q[k][None])**2).sum(2))@C[k])
sd=np.median([val(k).std() for k in range(len(B)) if B[k]==1]); R=[]
for k in range(len(B)):
    v=c0[k]+lin[k]@xb+C[k]@np.exp(-(A[k]*(xb-Q[k])**2).sum(1))
    if B[k]==1: R.append((L[k],c0[k],lin[k],C[k],A[k],Q[k]))
    else:
        rho=sd/val(k).std(); print('side row',k,'range',L[k],U[k],'value at the listed point',v,'rho',rho)
        if L[k]>-1e299: R.append((ub+rho*L[k],rho*c0[k],rho*lin[k],rho*C[k],A[k],Q[k]))
        if U[k]<1e299: R.append((ub-rho*U[k],-rho*c0[k],-rho*lin[k],-rho*C[k],A[k],Q[k]))
f=open('runs/%s.bin'%nm,'wb'); f.write(struct.pack('ii',len(R),len(X)))
for a in (lo,hi,I.astype(float)): f.write(a.tobytes())
for l,c,li,cc,a,q in R: f.write(np.array([len(cc),l,c],float).tobytes()); [f.write(np.ascontiguousarray(z,float).tobytes()) for z in (li,cc,a,q)]
f.close(); F=lambda x:max(l-c-li@x-cc@np.exp(-(a*(x-q)**2).sum(1)) for l,c,li,cc,a,q in R); print(nm,'rows',len(R),'terms',sorted({len(r[3]) for r in R}),'UB %.12f ub %.12f'%(best[0],ub),'max at listed',F(xb))
np.save('runs/%s_x.npy'%nm,xb)
