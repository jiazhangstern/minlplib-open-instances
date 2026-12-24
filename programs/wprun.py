"""wprun.py name relgap seconds threads : reads exponents, feed, loss limit and the listed design from the model and runs wp"""
import sys,subprocess; from show import *
nm,gap,TL,NT=sys.argv[1],float(sys.argv[2]),sys.argv[3],sys.argv[4]; P=read(nm); X=sorted([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x)); x=X[0]; O=objective(P,x)
pw=[]
for k in range(P.m):
    e=P.con[k]
    if e and e[0]=='*' and e[1][0]=='^' and e[1][1][0]=='v': pw.append((e[1][1][1],float(e[1][2][1]),e[2][1],next(j for j,c in P.J[k].items() if c)))      # r, exponent, inflow, reject flow
n=len(pw)//2; fib,stk=pw[:n],pw[n:]; assert [q[0] for q in fib]==[q[0] for q in stk]==list(range(n)); assert all(P.lb[i]==.1 and P.ub[i]==.9 for i in range(n))
bal={}
for k in range(P.m):
    q=[(j,float(c)) for j,c in P.J[k].items() if c]
    if (not P.con[k] or P.con[k][0]=='n') and len(q)==3 and P.cl[k]==P.cu[k]==0 and sorted(c for _,c in q)==[-1,1,1]: i=[j for j,c in q if c==-1][0]; bal[i]=[j for j,c in q if c==1]
acc=lambda q:[j for j in bal[q[2]] if j!=q[3]][0]; F={}; feed={}; out={}
def mono(e):
    if e[0]=='+': return [m for a in e[1:] for m in mono(a)]
    assert e[0]=='*'; return [(e[1][1],e[2][1])]
for k in range(P.m):
    e=P.con[k]
    if e and e[0]=='+':
        lin=[(j,float(c)) for j,c in P.J[k].items() if c]; t=[j for j,c in lin if c==-1][0]
        for b,f in mono(e): F[f,t]=b
        for j,c in lin:
            if c>0: feed[t]=(j,c)
Fi=[q[2] for q in fib]; Si=[q[2] for q in stk]; fd=[feed[t][0] for t in Fi]; assert [feed[t][0] for t in Si]==fd; cF={feed[t][1] for t in Fi}; cS={feed[t][1] for t in Si}; assert len(cF)==len(cS)==1; cF,cS=cF.pop(),cS.pop()
outs=sorted({t for f,t in F}-set(Fi)-set(Si)); sink={}
for (f,t),b in F.items():
    if t in outs: sink.setdefault(t,[]).append(f)
kind={}
for t,fs in sink.items(): kind[t]=('acc' if set(fs)<={acc(q) for q in pw} else 'rej','F' if set(fs)<={acc(q) for q in fib}|{q[3] for q in fib} else 'S'); assert len(fs)==n
ob=[j for j,c in P.g.items() if c]; assert len(ob)==1 and kind[ob[0]]==('rej','S') and P.g[ob[0]]==1; lim=[(P.cu[k]/float(c),j) for k in range(P.m) if (not P.con[k] or P.con[k][0]=='n') for j,c in P.J[k].items() if c and len([1 for z in P.J[k].values() if z])==1]; assert len(lim)==1 and kind[lim[0][1]]==('acc','F'); Fm=lim[0][0]/cF
# the same binary must route fibre and sticky of a stream
for i in range(n):
    for t in range(n): assert F[acc(fib[i]),Fi[t]]==F[acc(stk[i]),Si[t]] and F[fib[i][3],Fi[t]]==F[stk[i][3],Si[t]]
aF=[t for t in outs if kind[t]==('acc','F')][0]; rF=[t for t in outs if kind[t]==('rej','F')][0]; aS=[t for t in outs if kind[t]==('acc','S')][0]; rS=[t for t in outs if kind[t]==('rej','S')][0]
for i in range(n): assert F[acc(fib[i]),aF]==F[acc(stk[i]),aS] and F[fib[i][3],rF]==F[stk[i][3],rS]
s0=[i for i in range(n) if x[fd[i]]>.5][0]; A=[next((t for t in range(n) if x[F[acc(fib[i]),Fi[t]]]>.5),100) for i in range(n)]; R=[next((t for t in range(n) if x[F[fib[i][3],Fi[t]]]>.5),100) for i in range(n)]; print(nm,'cells',n,'exponents',[q[1] for q in fib],[q[1] for q in stk],'feed',cF,cS,'loss limit share',Fm,'listed',O,'design start',s0,'accept->',A,'reject->',R,'r',x[:n],flush=True)
Sm=O*(1-gap)/cS; a=['./wp',str(n),repr(float(Sm)),repr(float(Fm*(1+1e-9))),TL,NT]+[repr(float(q[1])) for q in fib]+[repr(float(q[1])) for q in stk]+[str(s0)]+list(map(str,A))+list(map(str,R))+[repr(float(z)) for z in x[:n]]; print('target value',Sm*cS,flush=True); subprocess.run(a)
