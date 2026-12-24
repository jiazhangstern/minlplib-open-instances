# recorded: ex8_3_2, ex8_3_3, ex8_3_4, ex8_3_5
cd . && cat > cstr.py <<'EOF'
"""ex8_3_2..5: five CSTRs, any bypass/recycle, a'=-(k1 a+K a^2), b'=k1 a-k2 b, maximise outlet b.
Fix outlet levels a_j. b_j=(sum lam_i b_i+k1 a_j tau)/(1+k2 tau), tau=(sum lam_i a_i-a_j)/R_j, R=k1 a+K a^2: ratio of linear functions of the mix lam, so a best mix is one tank with a_i>=a_j (or a two-tank mix with tau=0, which adds
no new point).  Hence the best network is a series:  B_k(a)=max_{a'>=a} (B_{k-1}(a') R+k1 a (a'-a))/(R+k2 (a'-a)).
Upper model: B_{k-1} piecewise linear in a' => ratio of linear functions on each cell => maximum at grid nodes (exact).  In a: every branch has second derivative >= -M, so B_k <= interpolant + M h^2/8.
Tanks with a<amin: b_j is a convex combination of b' and k1 a_j/k2, so they never exceed max(b', k1 amin/k2)."""
import sys,re; from show import *; from ledger import rec; import numpy as np; from numba import njit,prange
@njit(parallel=True)
def stage(A,B,k1,k2,K):
    n=len(A); o=B.copy(); ar=np.arange(n); m2=np.zeros(n)
    for i in prange(n):
        a=A[i]; R=k1*a+K*a*a; best=B[i]; bj=i; mm=0.
        for j in range(i,n):
            b=B[j]; d=A[j]-a; N=b*R+k1*a*d; D=R+k2*d; f=N/D
            if f>best: best=f; bj=j
            N1=b*(k1+2*K*a)+k1*A[j]-2*k1*a; N2=2*b*K-2*k1; D1=k1+2*K*a-k2; D2=2*K
            g=(N2*D-N*D2)/D**2-2*D1*(N1*D-N*D1)/D**3
            if -g>mm: mm=-g
        o[i]=best; ar[i]=bj; m2[i]=mm
    return o,ar,m2.max()
def parse(nm):
    P=read(nm); nz=lambda k:{j:float(c) for j,c in P.J[k].items() if c}
    a0=-nz(0)[105]; k1=-nz(60)[30]; k2=-nz(65)[31]; t=s(P.con[40]); k3=float(re.match(r'neg\(\(\(([\d.e+-]+)\*x30\)\*x30\)\)',t)[1]); st=2. if '(-2*x92)-x90' in s(P.con[20]) else 1.
    assert st==2. or 'neg((x90 + x92))' in s(P.con[20]); return P,a0,k1,k2,st*k3,k3
def point(P,a0,k1,k2,K,k3,a):     # series of five tanks with outlet levels a[0]>..>a[4]
    x=np.zeros(P.n); F=100.; ca=[a0]; cb=[0.]; cc=[0.]; cd=[0.]
    for j in range(5):
        t=(ca[-1]-a[j])/(k1*a[j]+K*a[j]**2); b=(cb[-1]+k1*a[j]*t)/(1+k2*t); x[85+j]=t*F; inn=(ca[-1],cb[-1],cc[-1],cd[-1]); x[5+4*j:9+4*j]=inn; ca.append(a[j]); cb.append(b); cc.append(cc[-1]+t*k2*b); cd.append(cd[-1]+t*k3*a[j]**2)
        x[30+4*j:34+4*j]=ca[-1],b,cc[-1],cd[-1]; x[j]=x[25+j]=F; x[90+3*j]=k1*a[j]; x[91+3*j]=k2*b; x[92+3*j]=k3*a[j]**2
        if j: x[50+5*(j-1)+j]=F
    x[105]=F; x[79]=F; x[80]=F; x[81:85]=ca[-1],cb[-1],cc[-1],cd[-1]; return x
if __name__=='__main__':
    for nm in sys.argv[1:]:
        P,a0,k1,k2,K,k3=parse(nm); X=min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x)); lv=-objective(P,X); amin=.45*lv*k2/k1; n=24001; A=np.linspace(amin,a0,n); h=A[1]-A[0]; B=np.full(n,-1e3); B[-1]=0.; ch=[]; al=0.
        # stage 1 only from the feed node: B_0 is -infinity elsewhere (use -1e3 only as a flag: single parent)
        a=A; R=k1*a+K*a*a; N=k1*a*(a0-a); D=R+k2*(a0-a); B=N/D; N1=k1*a0-2*k1*a; D1=k1+2*K*a-k2; g=(-2*k1*D-N*2*K)/D**2-2*D1*(N1*D-N*D1)/D**3; al=max(0,-g.min()*1.05)*h*h/8; B=B+al; tot=[al]
        for k in range(4): B,ar,M=stage(A,B,k1,k2,K); ch.append(ar); al=M*1.05*h*h/8; B=B+al; tot.append(al)
        ub=max(B.max(),k1*amin/k2)*(1+1e-12)+1e-12; i=int(B.argmax()); seq=[A[i]]
        for ar in ch[::-1]: i=int(ar[i]); seq.append(A[i])
        from scipy.optimize import minimize
        a=np.array(seq[::-1]); q=minimize(lambda v:-point(P,a0,k1,k2,K,k3,v)[82],a,method='Nelder-Mead',options=dict(xatol=1e-12,fatol=1e-16,maxiter=20000,maxfev=20000)); x=point(P,a0,k1,k2,K,k3,q.x)
        print(nm,'k',k1,k2,K,'a0',a0,'listed',lv,'upper bound',ub,'allowances %.1e'%sum(tot),'series point',-objective(P,x),'viol %.1e'%violation(P,x),'levels',np.round(q.x,5),flush=True)
        best=x if violation(P,x)<1e-7 and objective(P,x)<objective(P,X)+1e-12 else X
        r=rec(nm,-ub,'numeric-cert','series of tanks is optimal among all 5-tank networks (single-source mixing argument); 1-D dynamic programme with curvature allowance',x=list(best)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
EOF
.venv/bin/python cstr.py ex8_3_2 ex8_3_3 ex8_3_4 ex8_3_5
