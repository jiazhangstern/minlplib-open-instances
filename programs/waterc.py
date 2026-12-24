"""water / waterx: continuous diameters.  Pipe cost K*(r q^2/D)^be (al=2be): on q in [ql,qu] q^al>=chord and q>=(q^2+ql qu)/(ql+qu), so cost >= w2*q^2/D^be + w1*D^-be, both jointly convex.
   Minimum diameter: D <= (r/m) q^2 -> chord in q.  Pump terms by McCormick on a supply interval that is bisected.  Piecewise MILP (HiGHS), pieces added where the solution needs them."""
import sys,time,math,itertools; from show import *; from ledger import rec; import numpy as np, highspy
nm=sys.argv[1]; TL=float(sys.argv[2]); TH=int(sys.argv[3]); rel=float(sys.argv[4]) if len(sys.argv)>4 else 8e-5
nz=lambda r:{j:c for j,c in r.items() if c}; P=read(nm); X=np.array(min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x))); UB=objective(P,X); XX=nm=='waterx'
o={'q':0,'d':28 if XX else 14,'h':42 if XX else 28,'s':44 if XX else 30,'p':52 if XX else 38}; rng=np.random.default_rng(0); pipes=[]; r=np.zeros(14); L=np.zeros(14); y0=np.ones(P.n)
qv=lambda x,i:(x[i]-x[14+i]) if XX else x[i]
base=.5*np.ones(P.n); c0=None
for i in range(14):
    J=nz(P.J[i]); u=[j for j,c in J.items() if c==1][0]; v=[j for j,c in J.items() if c==-1][0]; assert set(J)=={u,v} and P.cl[i]==P.cu[i]==0; pipes.append((u-o['h'],v-o['h'])); x=np.ones(P.n); 
    if XX: x[14+i]=0
    r[i]=-(activity(P,i,x)-x[u]+x[v]); x=rng.uniform(.2,2,P.n)
    if XX: x[14*int(rng.integers(0,2))+i]=0.
    assert abs(activity(P,i,x)-(x[u]-x[v]-r[i]*qv(x,i)*abs(qv(x,i))/x[o['d']+i]**5.33))<1e-9*(1+abs(activity(P,i,x)))
f15=lambda dd:-(activity(P,15,np.r_[np.zeros(o['d']),dd,np.zeros(P.n-o['d']-14)])); 
for i in range(14): d=np.full(14,1.); d2=d.copy(); d2[i]=2.; L[i]=(f15(d2)-f15(d))/(2**1.29-1)
d=rng.uniform(.15,2,14); assert abs(f15(d)-(L*d**1.29).sum())<1e-8*f15(d); x=rng.random(P.n); hs,hh=o['s'],o['h']; assert abs(activity(P,14,x)-(x[o['p']]-1.02*x[hs]*(x[hh]-6.5)-1.02*x[hs+1]*(x[hh+1]-3.25)))<1e-12
assert nz(P.J[24])=={hs:-.2,hs+1:-.17,o['p']+2:1.}; g={j:c for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)) if c}; assert g=={**{o['p']:10.,o['p']+1:1.,o['p']+2:10.},**({55:1.} if XX else {})}; cq=1. if XX else 0.
dem=np.zeros(10); 
for k in range(16,24):
    J=nz(P.J[k]); inn=[i for i in range(14) if J.get(i)==1]; out=[i for i in range(14) if J.get(i)==-1]; nd={pipes[i][1] for i in inn}|{pipes[i][0] for i in out}; assert len(nd)==1 and P.cl[k]==P.cu[k]; nd=nd.pop(); dem[nd]=P.cl[k]; assert nd>1 or J[hs+nd]==1; assert not XX or all(J[14+i]==-J[i] for i in inn+out)
nodes=sorted({a for p in pipes for a in p}); print('nodes',nodes)

al=2*1.29/5.33; be=1.29/5.33; m=.15**5.33; Kc=.069*0+L*r**be; cmin=L*.15**1.29; T=dem.sum(); D_=[v for v in nodes if v>=2]; lbH={v:P.lb[hh+v] for v in nodes}; ubH={v:P.ub[hh+v] for v in nodes}; s1=(P.lb[hs],P.ub[hs]); s2=(P.lb[hs+1],P.ub[hs+1])
Q=np.array([qv(X,i) for i in range(14)]); DH=np.array([X[hh+u]-X[hh+v] for u,v in pipes]); dia=X[o['d']:o['d']+14]
print(nm,'UB',UB,'viol',violation(P,X),'supply',X[hs:hs+2],s1,s2,'heads',X[hh:hh+10].round(3)); print('lb heads',lbH,'pipes',[(p,round(q,4),round(d,3),round(z,2)) for p,q,d,z in zip(pipes,Q,dia,DH)],flush=True)
brk={i:sorted({round(abs(float(Q[i])),12)}) for i in range(14)}; cuts={i:[] for i in range(14)}
def pcut(q0,D0): v=q0*q0*D0**-be; return v-2*v+be*v, 2*q0*D0**-be, -be*v/D0       # p>=A0+A1 q+A2 D
def rcut(D0): v=D0**-be; return v*(1+be), -be*v/D0                                 # r>=B0+B1 D
for _ in range(20000): q0,D0,q1,D1=10**rng.uniform(-4,.5),10**rng.uniform(-3,1.5),10**rng.uniform(-4,.5),10**rng.uniform(-3,1.5); A=pcut(q0,D0); B=rcut(D0); assert q1*q1*D1**-be>=A[0]+A[1]*q1+A[2]*D1-1e-10*(1+q1*q1*D1**-be) and D1**-be>=B[0]+B[1]*D1-1e-10*D1**-be
def model(a,b,hb,mip,obj=None,cutoff=None):
    H=highspy.Highs(); H.setOptionValue('output_flag',False); H.setOptionValue('threads',TH); inf=highspy.kHighsInf; N=[0]; C=[]
    def var(l,u,c=0.,I=False): H.addVar(l,min(u,inf)); C.append(c); (I and mip) and H.changeColIntegrality(N[0],highspy.HighsVarType.kInteger); N[0]+=1; return N[0]-1
    def row(q,l,u): H.addRow(max(l,-inf),min(u,inf),len(q),np.array(list(q),dtype=np.int32),np.array(list(q.values()),float))
    x1=var(a,b,2.); x2=var(T-b,T-a,1.7); row({x1:1.,x2:1.},T,T); Hn={v:var(*hb[v]) for v in nodes}; p1=var(0,inf,10.2); p2=var(0,inf,10.2)
    for p,x,l,u,h,c in ((p1,x1,a,b,0,6.5),(p2,x2,T-b,T-a,1,3.25)): hl,hu=hb[h][0]-c,hb[h][1]-c; row({p:1.,x:-hl,Hn[h]:-l},-l*hl-l*c,inf); row({p:1.,x:-hu,Hn[h]:-u},-u*hu-u*c,inf)
    F={v:{} for v in nodes}; F[0][x1]=1.; F[1][x2]=1.; tab=[]; Y={}
    for i,(u,v) in enumerate(pipes):
        df={Hn[u]:1.,Hn[v]:-1.}; tot={}
        for d,(t,h) in enumerate(((u,v),(v,u))):
            Dm=hb[t][1]-hb[h][0]; Dl=max(hb[t][0]-hb[h][1],0.)
            if Dm<=0: continue
            cap=min(2. if XX else T,T,math.sqrt(Dm*2**5.33/r[i])); bp=[0.]+[z for z in brk[i] if 1e-7<z<cap*(1-1e-7)]+[cap]; ys={}
            for ql,qu in zip(bp[:-1],bp[1:]):
                y=var(0,1,cmin[i],True); q=var(0,qu,cq); D=var(0,Dm); p=var(0,inf); w=var(0,inf); e=var(0,inf,1.)       # cost = cmin*y + e
                row({q:1.,y:-qu},-inf,0); row({q:1.,y:-ql},0,inf); row({D:1.,y:-Dm},-inf,0); row({D:1.,y:-Dl},0,inf); tot[y]=1.; ys[y]=1.; F[t][q]=-1.; F[h][q]=1.; df[D]=-1. if d==0 else 1.
                k=r[i]/m; row({D:1.,q:-k*(ql+qu),y:k*ql*qu},-inf,0)                        # min diameter
                a1=(qu**al-ql**al)/(qu-ql); a0=max(ql**al-a1*ql,0.); w2=Kc[i]*a1/(ql+qu); w1=Kc[i]*(a0+a1*ql*qu/(ql+qu)); row({e:1.,y:cmin[i],p:-w2,w:-w1},0,inf)
                for q0,D0 in [(z,zz) for z in (max(ql,qu*.3),qu) for zz in (Dm*.05,Dm*.25,Dm*.8)]+[c for c in cuts[i] if .5*ql<=c[0]<=2*qu and c[1]<=Dm*1.01]: A=pcut(q0,D0); row({p:1.,y:-A[0],q:-A[1],D:-A[2]},0,inf); B=rcut(D0); row({w:1.,y:-B[0],D:-B[1]},0,inf)
                tab.append((i,d,ql,qu,y,q,D,p,w,e,w2,w1))
            Y[i,d]=ys
        row(df,0,0); row(tot,1,1)
    for v in nodes: row(F[v],dem[v],dem[v])
    for v in D_:
        z={}
        for (i,d),ys in Y.items():
            if (pipes[i][1] if d==0 else pipes[i][0])==v: z.update(ys)
        row(z,1,inf)
    if cutoff is not None: row({j:c for j,c in enumerate(C) if c},-inf,cutoff)
    if obj is None: [H.changeColCost(j,c) for j,c in enumerate(C)]
    else: H.changeColCost(Hn[obj[0]],obj[1])
    return H,tab,Hn
def heads0(a,b):
    hb={v:[lbH[v],ubH[v]] for v in nodes}; H2=3.25+UB/(10.2*(T-b)) if T-b>.05 else np.inf; H1=6.5+UB/(10.2*a) if a>.05 else np.inf; H1=min(H1,(H2 if b<min(dem[D_]) else np.inf)+max(r)*b*b/m); assert np.isfinite([H1,H2]).all(),(a,b,H1,H2)
    hb[1][1]=min(H2,ubH[1]); hb[0][1]=min(H1,ubH[0]); hm=H2 if b<min(dem[D_]) else max(H1,H2)
    for v in D_: hb[v][1]=min(hm,ubH[v])
    return hb
def obbt(a,b,hb,cut,rounds=8):
    for _ in range(rounds):
        w=sum(h[1]-h[0] for h in hb.values())
        for v in nodes:
            for s in (1,-1):
                H,_,_=model(a,b,hb,False,(v,s),cut); H.run()
                if H.getModelStatus()==highspy.HighsModelStatus.kInfeasible: return None
                assert H.getModelStatus()==highspy.HighsModelStatus.kOptimal,H.getModelStatus(); z=s*H.getInfo().objective_function_value
                if s>0: hb[v][0]=max(hb[v][0],z-1e-5)
                else: hb[v][1]=min(hb[v][1],z+1e-5)
            if hb[v][0]>hb[v][1]: return None
        if sum(h[1]-h[0] for h in hb.values())>.93*w: break
    return hb
def selftest():
    x1=float(X[hs]); a,b=max(0,x1-.05),x1+.05; hb=heads0(a,b); assert all(hb[v][0]-1e-6<=X[hh+v]<=hb[v][1]+1e-6 for v in nodes); hb2=obbt(a,b,{v:list(h) for v,h in hb.items()},UB*(1+1e-7)); assert hb2 and all(hb2[v][0]-1e-4<=X[hh+v]<=hb2[v][1]+1e-4 for v in nodes),hb2
    for h in (hb,hb2):
        H,tab,Hn=model(a,b,h,True); hit=set()
        for i,d,ql,qu,y,q,D,p,w,e,w2,w1 in tab:
            on=(Q[i]>=0)==(d==0) and ql-1e-9<=abs(Q[i])<=qu+1e-9 and i not in hit
            if on: hit.add(i)
            H.changeColBounds(y,float(on),float(on)); on and H.changeColBounds(q,abs(Q[i])-1e-7,abs(Q[i])+1e-7)
        assert len(hit)==14; H.run(); assert H.getModelStatus()==highspy.HighsModelStatus.kOptimal,H.getModelStatus(); v=H.getInfo().objective_function_value; print('self-test: relaxation at the listed flows',v,'<= UB',UB,flush=True); assert v<=UB*(1+1e-6)
selftest(); t0=time.time(); thr=UB*(1-rel); eps=min(dem[D_])*.8; lo=max(s1[0],T-s2[1],0); hi=min(s1[1],T-s2[0],T); g=[lo]+([eps] if lo<eps else [])+[z for z in np.linspace(0,hi,6)[1:] if z>eps*1.05]; g[-1]=min(g[-1],T-.06) if hi>T-.06 else g[-1]; print('supply-1 grid',g); todo=[(g[i],g[i+1]) for i in range(len(g)-1)]; done=[]; nmip=0; nod=0; tp=time.time(); assert g[-1]==hi
import json; SF='runs/%s_state.json'%nm; prior=0; resume='resume' in sys.argv
if resume: S_=json.load(open(SF)); todo=[tuple(t) for t in S_['open']]; done=[S_['done_min']]; nmip=S_['nmip']; nod=S_['nod']; [(lambda kk: brk.__setitem__(kk,sorted(set(brk.get(kk,[]))|set(v))))(__import__('ast').literal_eval(k)) for k,v in S_['brk'].items()]; print('resuming, open',todo,'min of closed',done,flush=True)
def save(op): json.dump({'open':op,'done_min':float(min(done+[UB])),'nmip':int(nmip),'nod':int(nod),'brk':{str(i):[float(z) for z in brk[i]] for i in (brk if isinstance(brk,dict) else range(len(brk)))}},open(SF,'w'))
while todo and time.time()-t0<TL:
    save([list(t) for t in todo]); a,b=todo.pop(0); hb=obbt(a,b,heads0(a,b),UB)
    if hb is None: print('  [%.4f,%.4f] no solution below UB (LP)  %.0fs'%(a,b,time.time()-t0),flush=True); done.append(UB); continue
    best=-1e9
    tight=False
    for it in range(40):
        H,tab,Hn=model(a,b,hb,True); H.setOptionValue('mip_rel_gap',2e-5 if tight or best>UB*(1-1e-3) else 5e-4); wast=tight or best>UB*(1-1e-3); H.setOptionValue('objective_bound',UB*1.0001); H.setOptionValue('time_limit',max(20,TL-(time.time()-t0))); H.run(); nmip+=1; I=H.getInfo(); st=H.getModelStatus(); nod+=max(I.mip_node_count,0)
        if st in (highspy.HighsModelStatus.kInfeasible,highspy.HighsModelStatus.kObjectiveBound): best=UB; break
        best=max(best,I.mip_dual_bound)
        if best>=thr: break
        z=np.array(H.getSolution().col_value); add=0; info=[]
        if not len(z): break
        for i,d,ql,qu,y,q,D,p,w,e,w2,w1 in tab:
            if z[y]<.5: continue
            q0,D0=z[q],max(z[D],1e-6); need=w2*q0*q0*D0**-be+w1*D0**-be; have=w2*z[p]+w1*z[w]; tr=max(Kc[i]*q0**al*D0**-be,cmin[i]); mdv=D0-r[i]/m*q0*q0
            if need-have>5e-3 and q0>0: cuts[i].append((float(q0),float(D0))); add+=1
            gap=tr-(cmin[i]+z[e])
            if (gap>1e-2 or mdv>.05*D0) and min(abs(q0-v)/max(q0,1e-9) for v in brk[i]+[0.])>1e-3:
                nb=q0 if gap>1e-2 else math.sqrt(D0*m/r[i]); nb=nb if min(abs(nb-v) for v in brk[i])>1e-3*nb else q0; brk[i]=sorted(brk[i]+[float(nb)]); add+=1
        if time.time()-tp>45: tp=time.time(); print('     it %d bound %.3f value %.3f added %d breakpoints %d nodes %d %.0fs'%(it,I.mip_dual_bound,I.objective_function_value,add,sum(map(len,brk.values())),I.mip_node_count,time.time()-t0),flush=True)
        if not add:
            if wast: break
            tight=True
    print('  [%.4f,%.4f] bound %.4f  heads S1 %s S2 %s rounds %d nodes %d  %.0fs'%(a,b,best,np.round(hb[0],2),np.round(hb[1],2),it+1,nod,time.time()-t0),flush=True)
    if best>=thr or b-a<1e-5: done.append(best)
    else: m_=min(max(float(z[0]),a+.15*(b-a)),b-.15*(b-a)) if len(z) else .5*(a+b); todo+=[(a,m_),(m_,b)]
save([list(t) for t in todo])
if not todo: lbv=min(done+[UB]); print(nm,'final bound',lbv,'UB',UB,'MILPs',nmip,'nodes',nod,round(time.time()-t0)); r_=rec(nm,float(lbv),'numeric','piecewise MILP on pipe flows (pipe cost q^a D^-b convexified on flow intervals), branching on the supply split; %d MILPs by HiGHS'%nmip,x=list(X)); print({k:r_[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
else: print('unfinished, open',todo)
