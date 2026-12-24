"""independent checks for parabol_p"""
import sys; av=sys.argv; exec(open('parabn.py').read().split("\nif __name__=='__main__':")[0]); rng=np.random.default_rng(5)
def march(U):
    v=np.zeros(N)
    for i in range(N):       # v_i^2 + L_ii v_i + (rest) = u_i : take the root continuous with the physical one (larger root)
        b=L[i,i]; k=L[i,:i]@v[:i]+c[i]-U[i]; dsc=b*b-4*k
        if dsc<0: return None
        v[i]=(-b+np.sqrt(dsc))/2
    return v
# 1. reduction: random controls -> full point -> original rows (all but the terminal row and the objective row) by the separate evaluator
wo=0; wobj=0; pts=[]
for t in range(12):
    U=np.clip(uv(v0)+rng.normal(size=N)*(.02*(t+1)) if t<8 else rng.random(N),0,1); v=march(U); F=X.copy(); F[V]=v; F[W]=M@v+m0; F[ku]=U; F[ob]=true(v); pts.append((v,true(v),h@v+h0))
    if t in(1,5,9): r=[max(P.cl[k]-a,a-P.cu[k]) for k in range(P.m) for a in [activity(P,k,F)]]; wo=max(wo,max(r[1:P.m-1])); wobj=max(wobj,abs(r[0]))
print('original rows violated by reduced points: worst %.1e'%wo,'objective row mismatch %.1e'%wobj)
# 2. the other root of the quadratic: v_i^2+15.8 v_i+...: is it allowed by the model?  it would need v_i < -7.9
print('smaller root would be about',-L[0,0]-0.0,'; ranges proved for v:',np.load('runs/parab4_0.npz')['l'].min(),np.load('runs/parab4_0.npz')['u'].max())
# 3. node bounds never exceed the true cost of feasible points inside the box
bad=0; n=0; marg=[]
for v,cst,hr in pts:
    pen=cst+max(hr,0)*0
    for w in (.02,.1):
        a=A_@v; lo=a-w*rng.random(r_); hi=a+w*rng.random(r_)
        try: b=node(lo,hi,mend=1e-4)[0]
        except Exception: continue
        if hr<=1e-9: n+=1; bad+=b>cst+1e-9; marg.append(cst-b)
        else:  # terminal row violated: the Lagrangian term mu*hr must cover it
            n+=1; y=node(lo,hi,mend=1e-4)[2]; bad+=b>cst+y[-1]/F1*hr+1e-9; marg.append(cst+y[-1]/F1*hr-b)
print('node bounds tested',n,'above the true value',bad,'smallest margin %.2e'%min(marg))
