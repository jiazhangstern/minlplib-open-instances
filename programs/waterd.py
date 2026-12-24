"""Pipe network with discrete sizes (water3/waters/watersbp/waterz).  Relaxation: head drop >= rho*q^2 on open pipes (convex), pump power = supply*(head-c) by McCormick on a supply interval;
   interval of the first supply is bisected.  Every solution of the model satisfies the relaxation."""
import sys,time,math,itertools,re; from show import *; from ledger import rec; import numpy as np, highspy
nm=sys.argv[1]; TL=float(sys.argv[2]); TH=int(sys.argv[3]); rel=float(sys.argv[4]) if len(sys.argv)>4 else 8e-5
nz=lambda r:{j:c for j,c in r.items() if c}; P=read(nm); X=np.array(min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x))); UB=objective(P,X); lin=lambda k: not P.con[k] or P.con[k][0]=='n'
# ---- recognise the network
rng=np.random.default_rng(0); pipes=[]; rho=[]; cost=[]
rk=[k for k in range(P.m) if lin(k) and P.cl[k]==P.cu[k]==0 and any(28<=j<42 and c==1 for j,c in nz(P.J[k]).items())]; ck=[k for k in range(P.m) if lin(k) and nz(P.J[k]).get(67)==1][0]; cr=nz(P.J[ck])
for i in range(14):
    r=nz(P.J[i]); hs=[j for j in r if 42<=j<52]; u=[j for j in hs if r[j]==1][0]; v=[j for j in hs if r[j]==-1][0]; assert set(r)=={u,v,52+i} and r[52+i]==-1 and P.cl[i]==P.cu[i]==0
    x=rng.random(P.n); assert abs(activity(P,i,x)-(x[u]-x[v]-x[52+i]-(x[i]**2-x[14+i]**2)*x[28+i]))<1e-12; pipes.append((u-42,v-42))
    q=[nz(P.J[k]) for k in rk if nz(P.J[k]).get(28+i)==1][0]; ks=[j for j in q if j!=28+i]; rho.append([-q[j] for j in ks]); cost.append([-cr[j] for j in ks])
assert len(cr)==1+14*7; K=7; x=rng.random(P.n); assert abs(activity(P,14,x)-(x[66]-1.02*x[44]*(x[42]-6.5)-1.02*x[45]*(x[43]-3.25)))<1e-12 and nz(P.J[66])=={44:-.2,45:-.17,68:1.} and P.cl[66]==P.cu[66]==0
g={j:c for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)) if c}; assert g=={66:10.,67:1.,68:10.}
bal={}; dem=np.zeros(10)
for k in range(15,23):
    r=nz(P.J[k]); assert P.cl[k]==P.cu[k]; b=P.cl[k]; inn=[i for i in range(14) if r.get(i)==1]; out=[i for i in range(14) if r.get(i)==-1]; assert all(r[14+i]==-r[i] for i in inn+out); node={pipes[i][1] for i in inn}|{pipes[i][0] for i in out}; assert len(node)==1; nd=node.pop(); dem[nd]=b
    if nd<2: assert r[44+nd]==1 and b==0
nodes=sorted({a for p in pipes for a in p}); D=[v for v in nodes if v>=2]; T=dem.sum(); lbH={v:P.lb[42+v] for v in nodes}; s1=(P.lb[44],P.ub[44]); s2=(P.lb[45],P.ub[45]); qmax=2.
print(nm,'UB',UB,'viol',violation(P,X),'pipes',pipes,'demand',dict(zip(D,dem[D])),'head lb',lbH,'supply',s1,s2); act=[(i,pipes[i],round(X[i]-X[14+i],4),round(X[28+i],3),round(X[42+pipes[i][0]]-X[42+pipes[i][1]],3)) for i in range(14) if X[i]+X[14+i]>1e-9]; print('listed open pipes',act,'supply',X[44:46],'heads',X[42:52].round(3),flush=True)
rho=np.array(rho); cost=np.array(cost); cuts={}; brk={}
for i in range(14):
    f=abs(X[i]-X[14+i])
    if f>1e-6: brk[i,int(np.argmin(abs(rho[i]-X[28+i])))]=[float(f)]
def model(a,b,hb,mip,obj=None,cutoff=None):
    H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',TH); inf=highspy.kHighsInf; N=[0]; C=[]
    def var(l,u,c=0.,I=False): H.addVar(l,min(u,inf)); C.append(c); (I and mip) and H.changeColIntegrality(N[0],highspy.HighsVarType.kInteger); N[0]+=1; return N[0]-1
    def row(r,l,u): H.addRow(max(l,-inf),min(u,inf),len(r),np.array(list(r),dtype=np.int32),np.array(list(r.values()),float))
    x1=var(a,b,2.); x2=var(T-b,T-a,1.7); row({x1:1.,x2:1.},T,T); Hn={v:var(*hb[v]) for v in nodes}; p1=var(0,inf,10.2); p2=var(0,inf,10.2)
    for p,x,l,u,h,c in ((p1,x1,a,b,0,6.5),(p2,x2,T-b,T-a,1,3.25)):
        hl,hu=hb[h][0]-c,hb[h][1]-c                                     # p >= x*(H-c)
        row({p:1.,x:-hl,Hn[h]:-l},-l*hl-l*c,inf); 
        if hu<1e4: row({p:1.,x:-hu,Hn[h]:-u},-u*hu-u*c,inf)
    Y={}; F={v:{} for v in nodes}; F[0][x1]=1.; F[1][x2]=1.; tab=[]
    for i,(u,v) in enumerate(pipes):
        lo_={Hn[u]:1.,Hn[v]:-1.}; up_={Hn[u]:1.,Hn[v]:-1.}; tot={}     # D=H_u-H_v:  D >= sum+ e - sum- chord -12(1-sum y);  D <= sum+ chord - sum- e +12(1-sum y)
        for d,(t,h) in enumerate(((u,v),(v,u))):
            ys={}
            for k in range(K):
                cap=min(qmax,T,math.sqrt(max(hb[t][1]-hb[h][0],0)/rho[i,k])); r_=rho[i,k]
                if cap<=1e-9: continue
                bp=[0.]+[z for z in sorted(brk.get((i,k),[])) if 1e-6<z<cap*(1-1e-6)]+[cap]
                for ql,qu in zip(bp[:-1],bp[1:]):
                    y=var(0,1,cost[i,k],True); q=var(0,qu); e=var(0,inf); row({q:1.,y:-qu},-inf,0); row({q:1.,y:-ql},0,inf); row({e:1.,q:-r_*(ql+qu),y:r_*ql*qu},-inf,0); ys[y]=1.; tot[y]=1.
                    F[t][q]=-1.; F[h][q]=1.
                    for q0 in [ql+(qu-ql)*f for f in (0.,.33,.67,1.)]+[z for z in cuts.get((i,k),[]) if ql<=z<=qu]:
                        if q0>0: row({e:1.,q:-2*r_*q0,y:r_*q0*q0},0,inf)
                    s_=1. if d==0 else -1.; lo_[e]=-s_; up_[e]=-s_; tab.append((i,k,y,q,e))
            if ys: Y[i,d]=ys
        for y in tot: lo_[y]=-12.; up_[y]=12.
        row(lo_,-12.,inf); row(up_,-inf,12.); row(tot,-inf,1)
    for v in nodes: f=F[v]; row(f,dem[v],dem[v])
    for m in range(1,len(D)+1):
        for S in itertools.combinations(D,m):
            r={}
            for (i,d),ys in Y.items():
                t,h=pipes[i] if d==0 else pipes[i][::-1]
                if h in S and t not in S: r.update(ys)
            row(r,1,inf)
    if cutoff is not None: row({j:c for j,c in enumerate(C) if c},-inf,cutoff)
    if obj is None:
        for j,c in enumerate(C): H.changeColCost(j,c)
    else: H.changeColCost({'x1':x1}.get(obj[0],Hn.get(obj[0])),obj[1])
    return H,tab,Hn
def heads0(a,b):
    hb={v:[lbH[v],1e3] for v in nodes}; rest=0.; mn=min(lbH[v] for v in D)
    hb[1][0]=max(hb[1][0],0); H2=3.25+UB/(10.2*(T-b)) if T-b>.2 else 1e3; H1=6.5+UB/(10.2*a) if a>.05 else 1e3; hb[1][1]=min(1e3,H2); hb[0][1]=min(1e3,H1); hm=max(hb[0][1],hb[1][1]) if a>1e-12 or b>=min(dem[D]) else hb[1][1]
    for v in D: hb[v][1]=hm
    return hb
def obbt(a,b,hb,cut,rounds=6):
    for _ in range(rounds):
        w=sum(h[1]-h[0] for h in hb.values())
        for v in nodes:
            for s in (1,-1):
                H,_,_=model(a,b,hb,False,(v,s),cut); H.run()
                if H.getModelStatus()==highspy.HighsModelStatus.kInfeasible: return None
                z=s*H.getInfo().objective_function_value
                if s>0: hb[v][0]=max(hb[v][0],z-1e-6)
                else: hb[v][1]=min(hb[v][1],z+1e-6)
            if hb[v][0]>hb[v][1]: return None
        if sum(h[1]-h[0] for h in hb.values())>.95*w: break
    return hb
def selftest():        # the listed solution must be feasible for the relaxation with cost <= UB
    x1=float(X[44]); a,b=max(0,x1-.05),x1+.05; hb=heads0(a,b); assert all(hb[v][0]-1e-6<=X[42+v]<=hb[v][1]+1e-6 for v in nodes),(hb,X[42:52]); hb2=obbt(a,b,{v:list(h) for v,h in hb.items()},UB*(1+1e-7)); assert hb2 is not None and all(hb2[v][0]-1e-5<=X[42+v]<=hb2[v][1]+1e-5 for v in nodes),(hb2,X[42:52])
    for h in (hb,hb2):
        H,tab,Hn=model(a,b,h,False); opn={}
        for i in range(14):
            if X[i]+X[14+i]>1e-9: opn[i]=int(np.argmin(abs(rho[i]-X[28+i]))); assert abs(rho[i][opn[i]]-X[28+i])<1e-6*X[28+i]
        for i,k,y,q,e in tab: H.changeColBounds(y,0.,1. if opn.get(i)==k else 0.)
        for i in opn: j=[y for ii,k,y,q,e in tab if ii==i and k==opn[i]]; assert j; H.addRow(1,1,len(j),np.array(j,dtype=np.int32),np.ones(len(j)))
        H.run(); assert H.getModelStatus()==highspy.HighsModelStatus.kOptimal,H.getModelStatus(); v=H.getInfo().objective_function_value; print('self-test: relaxation value of the listed design',v,'<= UB',UB); assert v<=UB*(1+1e-6)
selftest()
t0=time.time(); thr=UB*(1-rel); eps=min(dem[D])*.8; lo=max(s1[0],T-s2[1]); hi=min(s1[1],T-s2[0]); print('supply-1 range',lo,hi)
g=[lo]+([eps] if lo<eps else [])+[z for z in np.linspace(0,hi,6)[1:] if z>eps*1.05]; todo=[(g[i],g[i+1]) for i in range(len(g)-1)]; done=[]; nmip=0; nod=0; tp=time.time()
import json; SF='runs/%s_state.json'%nm; prior=0; resume='resume' in sys.argv
if resume: S_=json.load(open(SF)); todo=[tuple(t) for t in S_['open']]; done=[S_['done_min']]; nmip=S_['nmip']; nod=S_['nod']; [(lambda kk: brk.__setitem__(kk,sorted(set(brk.get(kk,[]))|set(v))))(__import__('ast').literal_eval(k)) for k,v in S_['brk'].items()]; print('resuming, open',todo,'min of closed',done,flush=True)
def save(op): json.dump({'open':op,'done_min':float(min(done+[UB])),'nmip':int(nmip),'nod':int(nod),'brk':{str(i):[float(z) for z in brk[i]] for i in (brk if isinstance(brk,dict) else range(len(brk)))}},open(SF,'w'))
while todo and time.time()-t0<TL:
    save([list(t) for t in todo]); a,b=todo.pop(0); hb=obbt(a,b,heads0(a,b),UB)
    if hb is None: print('  [%.4f,%.4f] no solution below UB (LP)  %.0fs'%(a,b,time.time()-t0),flush=True); done.append(UB); continue
    best=-1e9
    tight=False
    for it in range(25):
        H,tab,Hn=model(a,b,hb,True); H.setOptionValue('mip_rel_gap',2e-5 if tight or best>UB*(1-1e-3) else 1e-3); wast=tight or best>UB*(1-1e-3); H.setOptionValue('objective_bound',UB*1.0001); H.setOptionValue('time_limit',max(20,TL-(time.time()-t0))); H.run(); nmip+=1; I=H.getInfo(); st=H.getModelStatus(); nod+=max(I.mip_node_count,0)
        if st in (highspy.HighsModelStatus.kInfeasible,highspy.HighsModelStatus.kObjectiveBound): best=UB; break
        best=max(best,I.mip_dual_bound)
        if best>=thr: break
        z=np.array(H.getSolution().col_value); add=0
        for i,k,y,q,e in tab:
            if len(z) and z[y]>.5:
                w=rho[i,k]*z[q]**2
                if w>z[e]+1e-3: cuts.setdefault((i,k),[]).append(float(z[q])); add+=1
                elif z[e]>w+2e-2 and min([abs(z[q]-v) for v in brk.get((i,k),[])]+[z[q]])>.02*z[q]: brk.setdefault((i,k),[]).append(float(z[q])); add+=1
        if not add:
            if wast: break
            tight=True
        if it%3==2 or time.time()-tp>60: tp=time.time(); print('     it %d bound %.3f value %.3f added %d breakpoints %d nodes %d %.0fs'%(it,I.mip_dual_bound,I.objective_function_value,add,sum(map(len,brk.values())),I.mip_node_count,time.time()-t0),flush=True)
    print('  [%.4f,%.4f] bound %.4f  heads S1 %s S2 %s rounds %d nodes %d  %.0fs'%(a,b,best,np.round(hb[0],2),np.round(hb[1],2),it+1,nod,time.time()-t0),flush=True)
    if best>=thr or b-a<1e-5: done.append(best)
    else: m=.5*(a+b); m=min(max(float(z[0]),a+.15*(b-a)),b-.15*(b-a)) if len(z) else m; todo+= [(a,m),(m,b)]; done_=best
save([list(t) for t in todo])
lbv=min(done+[UB]) if not todo else None; print(nm,'final bound',lbv,'UB',UB,'MILPs',nmip,'nodes',nod,round(time.time()-t0))
if lbv is not None: r=rec(nm,float(lbv),'numeric','convex head-loss relaxation of the discrete pipe network, branching on the supply split; %d MILPs by HiGHS'%nmip,x=list(X)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
