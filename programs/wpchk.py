import numpy as np,subprocess,sys; rng=np.random.default_rng(int(sys.argv[1])); a=[.29,.13,.06,.15,.2]; b=[.74,.79,.71,.8,.7]; n=5; done=0; exc=0; cont=0
def ab(s,A,R,r,ex,kind):
    M=np.eye(n); f=np.zeros(n); f[s]=1; q=[r[i]**ex[i] for i in range(n)]
    for i in range(n):
        if A[i]<n: M[A[i],i]-=1-q[i]
        if R[i]<n: M[R[i],i]-=q[i]
    x=np.linalg.solve(M,f); return sum(x[i]*(q[i] if kind=='S' else 1-q[i]) for i in range(n) if (R if kind=='S' else A)[i]==100)
while done<400:
    s=int(rng.integers(5)); A=[int(rng.choice([0,1,2,3,4,100])) for _ in range(5)]; R=[int(rng.choice([0,1,2,3,4,100])) for _ in range(5)]; r=[float(rng.choice([.1,.9,rng.uniform(.1,.9)])) for _ in range(5)]
    try: S,F=ab(s,A,R,r,b,'S'),ab(s,A,R,r,a,'F')
    except Exception: continue
    if not(1e-7<S<.05 and 0<=F<.4): continue
    o=subprocess.run(['./wp_t','5',repr(float(S*(1+1e-7))),repr(float(F*(1+1e-9)+1e-15)),'5','1']+list(map(repr,a+b))+[str(s)]+list(map(str,A+R))+list(map(repr,r)),env={'FOLLOW':'1'},capture_output=True,text=True); err=o.stderr.split(); o=o.stdout.splitlines()[-1]; w=o.split('nodes containing it ')[1]; cont+=int(w.split(',')[0]); e_=int(w.split('excluded ')[1]); exc+=e_; done+=1
    if e_:
        M=np.eye(n); q=[r[i]**a[i] for i in range(n)]
        for i in range(n):
            if A[i]<n: M[A[i],i]-=1-q[i]
            if R[i]<n: M[R[i],i]-=q[i]
        rc={s}; 
        for _ in range(9): rc|={t for i in rc for t in (A[i],R[i]) if t<n}
        ex={i for i in rc if 100 in (A[i],R[i])}
        for _ in range(9): ex|={i for i in rc if A[i] in ex or R[i] in ex}
        print('excluded by rule',err,'start',s,'A',A,'R',R,'S',S,'F',F,'condition %.1e'%np.linalg.cond(M),'cells that never reach an outlet',sorted(rc-ex))
print('random designs',done,'nodes containing them',cont,'WRONGLY EXCLUDED',exc)
