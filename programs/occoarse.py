import sys,numpy as np,cvxpy as cp; from octube import build,ub_
import octube
for N in (200,1000):
    h=20./N; octube.N,octube.h=N,h; ub,x=ub_(N); a=.2*h; b=.02*h
    for name in ('flat tube','propagated tube'):
        L=-np.ones(N+1); U=np.full(N+1,2**.5); YL=np.full(N+1,-10.); YU=np.full(N+1,38.3); L[0]=U[0]=0; YL[0]=YU[0]=10
        if name[0]=='p':
            for i in range(N): YL[i+1]=max(YL[i+1],YL[i]+h*L[i]); YU[i+1]=min(YU[i+1],YU[i]+h*U[i]); L[i+1]=max(L[i+1],L[i]-a*L[i]**2-b*YU[i]-.2*h); U[i+1]=min(U[i+1],U[i]-a*U[i]**2-b*YL[i]+.2*h)
        v,y,w,u,J,C=build(L,U); p=cp.Problem(cp.Minimize(J),C); p.solve(solver=cp.CLARABEL); print('steps',N,name,'local optimum %.5f relaxation %.5f gap %.2e'%(ub,p.value,(ub-p.value)/ub))
