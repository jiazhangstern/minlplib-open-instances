"""ghg_2veh without SCIP: total(s) >= F(0,a)+W(a,b)+F(b,200) for every split s in [a,b]; F and W from the interval/mean-value branch and bound ghg.cpp (see ghgdp.py).  args: GAP seconds threads"""
from ghg import *; import ghg as G, time, sys, itertools; t0=time.time(); GAP,TL,NT=float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3])
Q2=read('ghg_2veh'); Y=min((solx(Q2,q) for q in readsol('ghg_2veh').values()),key=lambda x:objective(Q2,x) if violation(Q2,x)<1e-6 else 1e9); UB=objective(Q2,Y)
def polys(P):       # every row  x_out = cubic polynomial in one design triple
    R=[]
    for k in range(P.m):
        if P.cl[k]!=P.cu[k]: continue
        try: p=full_poly(P,k)
        except Exception: continue
        if p is None: continue
        J=sorted({j for t in p for j in t})
        for d in range(0,P.n,14):
            tr=(d,d+1,d+2); o=[j for j in J if j not in tr]
            if len(o)==1 and set(tr)<=set(J) and p.get((o[0],)) and all(o[0] not in t or t==(o[0],) for t in p):
                s_=p.pop((o[0],)); q={}
                for t,c in p.items(): e=[0,0,0]; [e.__setitem__(tr.index(i),e[tr.index(i)]+1) for i in t]; q[tuple(e)]=-c/s_
                q[0,0,0]=q.get((0,0,0),0.)+P.cu[k]/s_; R.append((d,o[0],q)); break
    return R
R2=polys(Q2); same=lambda a,b:max(abs(a.get(k,0)-b.get(k,0)) for k in set(a)|set(b))<1e-9; hit={}
for d,o,q in R2: hit.setdefault(d,{}).update({i:o for i,p in enumerate(PL) if same(p,q)})
print('polynomial rows in ghg_2veh by vehicle',{d:sum(1 for r in R2 if r[0]==d) for d in hit},'matched to the seven of ghg_3veh',hit); assert sorted(hit)==[0,14] and all(sorted(h)==list(range(7)) for h in hit.values())
for d in (0,14):
    h=hit[d]; print(' vehicle',d//14+1,'design box',[(round(Q2.lb[d+j],6),round(Q2.ub[d+j],6)) for j in range(4)],'x4,x5 ranges',[(Q2.lb[h[i]],Q2.ub[h[i]]) for i in (0,1)],'limits',[(Q2.lb[h[i]],Q2.ub[h[i]]) for i in (2,3,4)])
    assert all(abs(Q2.lb[d+j]-P.lb[j])<1e-9 and abs(Q2.ub[d+j]-P.ub[j])<1e-9 for j in range(4))
G.AL,G.BL=11.0+1e-7,.32-1e-7; s0=float(Y[28]); tot=float(M(200)-M(0)); assert Q2.lb[28]>=0 and Q2.ub[28]<=200.000001
r=query([(0,s0,0,s0),(s0,200,s0,200)],nt=NT,tol=1e-6); lo,hi=[sum(r[k,c]*(M(b)-M(a)) for k,(a,b) in enumerate(((0,s0),(s0,200)))) for c in (0,1)]
print('control at the listed split %.6f: least cost in [%.7f, %.7f], listed %.7f'%(s0,lo,hi,UB),'%.0fs'%(time.time()-t0),flush=True); assert abs(hi-UB)<2e-4 and lo<=UB+1e-6
target=UB*(1-GAP); D={}; n=0
def need(qs):
    global n; qs=[q for q in dict.fromkeys(qs) if q not in D]
    if qs:
        z=query([(q[1],q[2],q[1],q[2]) if q[0]=='F' else (q[1]-.01,q[1],q[2],q[2]+.01) for q in qs],nt=NT,tol=1e-5,mx=3000000,tmo=900); assert len(z)==len(qs); n+=len(qs)
        for q,l in zip(qs,z[:,0]): D[q]=min(l,.2473608574597)
Mx=lambda a,b:float(M(b)-M(a)); F=lambda a,b:0. if b<=a else D['F',a,b]*Mx(a,b); W=lambda a,b:(.212 if a==0 else D['W',a,b])*Mx(a,b)
C=[(200.*i/40,200.*(i+1)/40) for i in range(40)]; done=[]
while C and time.time()-t0<TL:
    need([('F',0.,a) for a,b in C if a>0]+[('F',b,200.) for a,b in C if b<200]+[('W',a,b) for a,b in C if a>0]); nx=[]; w=9e9
    for a,b in C:
        v=F(0.,a)+W(a,b)+F(b,200.); w=min(w,v)
        if v>=target: done.append((a,b,v))
        else: m=.5*(a+b); nx+=[(a,m),(m,b)]
    print('round: cells',len(C),'open',len(nx)//2,'lowest %.6f target %.6f'%(w,target),'problems',n,'%.0fs'%(time.time()-t0),flush=True); C=nx
if not C:
    done.sort(); assert done[0][0]==0 and done[-1][1]==200 and all(x[1]==y[0] for x,y in zip(done,done[1:])); print('PROVED ghg_2veh >= %.9f listed %.9f relgap %.2e cells %d'%(target,UB,(UB-target)/target,len(done)))
