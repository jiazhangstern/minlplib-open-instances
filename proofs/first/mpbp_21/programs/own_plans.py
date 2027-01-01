"""true plans made here (own moves, own flow program, own simulation and check on the ORIGINAL .nl file) are followed to their closed part; the relaxation of that part, with its thresholds, exclusions and answers, must contain them.
python work/own_plans.py SECONDS SEED STATE..."""
import sys,os,json,time; sys.path[:0]=['work','.']; os.environ.setdefault('MC','1'); os.environ.setdefault('FEN','work/fen_21.jsonl')
from cls import *; from own_nl import NL; import common; import cls,esc30,case30 as C,ctree as X,probe,highspy
N=NL(common.NL+'mpbp_21.nl'); cm=CM('mpbp_21'); D=cm.D; A=cm.arcs; n=len(A); inf=1e30
tl,seed=float(sys.argv[1]),int(sys.argv[2]); rng=np.random.default_rng(seed); t0=time.time()
Rw=[N.row(c) for c in range(N.m)]; import scipy.sparse as sp
def mat(d):
    I=[];J=[];V=[];
    for c,r in enumerate(Rw):
        for k,v in r.items():
            if len(k)==d: I.append(c); J.append(k); V.append(v)
    return np.array(I),J,np.array(V)
I1,J1,V1=mat(1); J1=np.array([k[0] for k in J1]); I2,J2,V2=mat(2); J2=np.array(J2); I0,_,V0=mat(0); K0=np.zeros(N.m); 
for i,v in zip(I0,V0): K0[i]+=v
intv=np.array(sorted(a[4] for a in A))
def viol(x):
    a=K0.copy(); np.add.at(a,I1,V1*x[J1]); np.add.at(a,I2,V2*x[J2[:,0]]*x[J2[:,1]]); return max(0,(N.lo-x).max(),(x-N.hi).max(),(N.rl-a).max(),(a-N.ru).max(),np.abs(x[intv]-np.round(x[intv])).max())
def obj(x): return N.objective(x)
Q0=cm.q; lay=layers(cm); S=cm.S
def simulate(f):
    """own forward simulation: shares of the three sources in every tank"""
    comp={}; amt={}
    for b in cm.B: comp[b]=np.zeros(len(S)); 
    H_={}
    for t in range(cm.T):
        new={}
        for b in cm.B:
            out=sum(f[i] for i in cm.outA.get((b,t),[])); tot=comp[b].sum(); new[b]=comp[b]*(1-out/tot) if tot>1e-9 else comp[b]*0.
            if tot<out-1e-6: return None
        for i in [i for b in cm.B for i in cm.inA.get((b,t),[]) if f[i]>0]:
            a=A[i]; src=np.eye(len(S))[S.index(a[1])] if a[1] in S else comp[a[1]]/max(comp[a[1]].sum(),1e-12); new[a[2]]=new[a[2]]+f[i]*src
        comp=new
        for b in cm.B: H_[b,t]=comp[b].copy()
    return H_
def point(f,z):
    H_=simulate(f)
    if H_ is None: return None,None
    x=np.zeros(N.n)
    for i,a in enumerate(A): x[a[0]]=f[i]; x[a[4]]=z[i]
    for (b,t),v in H_.items(): x[D.inv[b,t]]=v.sum()
    for (q,b,t),c in D.Cvar.items(): x[c]=float(D.qs[q]@H_[b,t]/H_[b,t].sum()) if H_[b,t].sum()>1e-9 else D.qs[q].min()
    for d in cm.Dn:
        for t in range(cm.T): j=[j for j in D.ext[d,t] if N.hi[j]>0][0]; x[j]=sum(f[i] for i in cm.inA.get((d,t),[]))
    return x,H_
Qs=quals(cm)
def flows(z,f0,its=12):
    """flows for a fixed on/off plan: linear programs with the qualities of the last point; quality limits as rows on source shares of the last point"""
    f=f0; best=None
    for it in range(its):
        H_=simulate(f)
        if H_ is None: H_={}
        m=H(); fv={i:m.var(A[i][5],A[i][6],float(cm.c[i])) for i in range(n) if z[i]}; I={(b,t):m.var(0,cm.cap[b,t]) for b in cm.B for t in range(cm.T)}
        for b in cm.B:
            for t in range(cm.T):
                m.row([(I[b,t],1)]+([(I[b,t-1],-1)] if t else [])+[(fv[i],-1) for i in cm.inA.get((b,t),[]) if i in fv]+[(fv[i],1) for i in cm.outA.get((b,t),[]) if i in fv],0,0)
        for s in S:
            for t in range(cm.T):
                L=[(fv[i],1) for i in cm.outA.get((s,t),[]) if i in fv]; q=D.sup[s,t]
                if q>0 and not L: return None
                if L: m.row(L,q,q)
        for d in cm.Dn:
            for t in range(cm.T):
                j=[j for j in D.ext[d,t] if N.hi[j]>0][0]; L=[(fv[i],1) for i in cm.inA.get((d,t),[]) if i in fv]
                if N.lo[j]>0 and not L: return None
                if L: m.row(L,N.lo[j],N.hi[j])
        for q,(qs,U) in enumerate(Qs):          # linearised quality amounts
            QI={k:m.var(0,max(qs)*cm.cap[k]) for k in I}; Qf={}
            for i in fv:
                b,d,t=A[i][1:4]
                if b in S: continue
                if t==0: return best
                c=H_.get((b,t-1)); p=float(np.dot(qs,c)/c.sum()) if c is not None and c.sum()>1e-9 else np.mean(qs); v0=c.sum() if c is not None else 0.
                Qf[i]=m.var(0,max(qs)*A[i][6])          # f*Q/I around the last point: p*f + f0/I0*(QI - p*I)
                r=min(1.,f[i]/v0) if v0>1e-6 else 0.; m.row([(Qf[i],1),(fv[i],-p),(QI[b,t-1],-r),(I[b,t-1],r*p)],0,0) if t else None
                if d in cm.Dn: u=U[cm.Dn.index(d)]; m.row([(QI[b,t-1],1),(I[b,t-1],-u)],-inf,0) if u<max(qs)-1e-9 else None
            for b in cm.B:
                for t in range(cm.T):
                    m.row([(QI[b,t],1)]+([(QI[b,t-1],-1)] if t else [])+[(fv[i],-qs[S.index(A[i][1])]) if A[i][1] in S else (Qf[i],-1) for i in cm.inA.get((b,t),[]) if i in fv]+[(Qf[i],1) for i in cm.outA.get((b,t),[]) if i in fv],0,0)
        h=m.model(True); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.run()
        if h.modelStatusToString(h.getModelStatus())!='Optimal': return best
        x=h.getSolution().col_value; g=np.zeros(n)
        for i,v in fv.items(): g[i]=x[v]
        P,_=point(g,z)
        if P is not None and viol(P)<1e-7:
            v=obj(P)
            if best is None or v>best[0]+1e-6: best=(v,g)
            elif it>3: return best
        f=g
    return best
def canon(f,z):
    """drop fillings too late to be used, then move transfers earlier (own code): a move needs the source tank not filled and the target tank not emptied one period earlier; deliveries: customer without a delivery there and no minimum later"""
    f=f.copy(); z=list(z); AT={a[1:4]:i for i,a in enumerate(A)}; late=0; last={0:cm.T-4,1:cm.T-3,2:cm.T-2}
    for i in range(n):
        if z[i] and A[i][2] in cm.B and A[i][3]>last[lay[A[i][2]]]: z[i]=0; f[i]=0.; late+=1
    ch=True
    while ch:
        ch=False
        for i in sorted((i for i in range(n) if z[i]),key=lambda i:A[i][3]):
            b,d,t=A[i][1:4]; k=AT.get((b,d,t-1))
            if b in S or k is None or z[k] or any(z[j] for j in cm.inA.get((b,t-1),[])): continue
            if d in cm.B: ok=not any(z[j] for j in cm.outA.get((d,t-1),[]))
            else: j,j1=[[j for j in D.ext[d,s] if N.hi[j]>0][0] for s in (t,t-1)]; ok=N.lo[j]<=0 and N.hi[j1]>=N.hi[j] and not any(z[q] for q in cm.inA.get((d,t-1),[]))
            if ok and A[k][6]>0: z[k],f[k],z[i],f[i]=1,f[i],0,0.; ch=True; break
    return f,z,late
def answer(k,f,z,H_):
    if k[0]=='Y': return int(any(z[i] for i in cm.inA.get((k[1],k[2]),[])))
    if k[0]=='Z': return int(any(z[i] and A[i][1]==k[1] for i in cm.inA.get((k[3],k[2]),[])))
    if k[0]=='D': return int(sum(z[i] for i in C.refs(cm,k[1]))>=k[2])
    q,b=k[1],k[2]; qs,U=Qs[q]; li=min(u for u in U if u<max(qs)); pq=lambda t:float(np.dot(qs,H_[b,t])/max(H_[b,t].sum(),1e-12)); TT=range(1,cm.T); 
    if k[0]=='R':
        ts=max(C.info(cm)[1][b]); TT=[k[3]] if not (k[3]>ts and lay[b]==0) else range(k[3],cm.T)
    return int(any(z[i] and pq(t-1)>li+1e-7 for t in TT for i in cm.outA.get((b,t),[])))
def inside(r,head,f,z,H_):
    """the relaxation of the closed record r with on/off plan, flows, contents and qualities of the true plan put in (widened by 1e-6 only)"""
    p=r['p']; An=X.parse(p); cm.VV=X.vvd(r.get('vv','')); cls.SLACK=False; T=r['T']; lv=head['levels'][r.get('lev',0)].split('|')
    try:
        m=esc30.model(cm,'0' if r.get('free') else C.spec(cm,An,lv),['T:%d:%d'%tuple(T)],1e-5)
        if r.get('free'): fenchel_add(m)
        else: C.fixer(cm,An,(1,) if r.get('dropq') else ())(m)          # without the exclusions: they may remove plans below the target, work/rev_excl.py looks at them
    finally: cm.VV={}
    out=[A[i][1:4] for i in range(n) if z[i] and i not in m.f]
    if out: return 'missing transfers %r'%out,None
    e=1e-6
    used=set(m.ix); kill={v for v in range(len(m.c)) if v not in used and m.l[v]==m.u[v]==0 and m.c[v]==0}
    def put(v,a):
        if v in kill: return          # quality left out in this part
        if a<m.l[v]-1e-5 or a>m.u[v]+1e-5: bad_.append((v,a,m.l[v],m.u[v]))
        m.l[v]=max(m.l[v],a-e); m.u[v]=max(m.l[v],min(m.u[v],a+e))
    bad_=[]
    for i in m.f: put(m.f[i],f[i]); (m.l.__setitem__(m.z[i],float(z[i])),m.u.__setitem__(m.z[i],float(z[i]))) if m.l[m.z[i]]<=z[i]<=m.u[m.z[i]] else bad_.append(('z',A[i][1:4],z[i]))
    for k,v in m.inv.items(): put(v,H_[k].sum())
    if not r.get('free'):
        for q,(qs,U) in enumerate(Qs):
            lo=min(qs)
            for k,v in m.QI[q].items(): put(v,float(np.dot(np.array(qs)-lo,H_[k])))
            for i,v in m.Qf[q].items():
                c=H_[A[i][1],A[i][3]-1]; put(v,f[i]*float(np.dot(np.array(qs)-lo,c)/c.sum()) if f[i]>0 else 0.)
    if bad_: return 'bounds %r'%bad_[:4],None
    h=m.model(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.setOptionValue('time_limit',30.)
    for k_ in ('mip_feasibility_tolerance','primal_feasibility_tolerance'): h.setOptionValue(k_,1e-7)          # boxes as narrow as the default tolerance 1e-6 are wrongly called infeasible (work/rev_diag3.py)
    h.run(); return h.modelStatusToString(h.getModelStatus()),h.getInfo().objective_function_value
def rest(r,head,f,z,H_,show=4):
    """the true plan put in exactly (z, flows, contents, quality amounts; thresholds free): least total violation of the rows, and the rows"""
    An=X.parse(r['p']); cm.VV=X.vvd(r.get('vv','')); lv=head['levels'][r.get('lev',0)].split('|')
    try: m=esc30.model(cm,'0' if r.get('free') else C.spec(cm,An,lv),['T:%d:%d'%tuple(r['T'])],1e-5); (fenchel_add if r.get('free') else C.fixer(cm,An,(1,) if r.get('dropq') else ()))(m)
    finally: cm.VV={}
    used=set(m.ix); m.c=[0.]*len(m.c); bv=0.
    def fx(v,a):
        nonlocal bv
        if v in used: bv=max(bv,m.l[v]-a,a-m.u[v]); m.l[v]=m.u[v]=a
    for i in m.f: fx(m.z[i],float(z[i])); fx(m.f[i],f[i])
    for k,v in m.inv.items(): fx(v,H_[k].sum())
    if not r.get('free'):
        for q,(qs,U) in enumerate(Qs):
            lo=min(qs)
            for k,v in m.QI[q].items(): fx(v,float(np.dot(np.array(qs)-lo,H_[k])))
            for i,v in m.Qf[q].items(): c=H_[A[i][1],A[i][3]-1]; fx(v,f[i]*float(np.dot(np.array(qs)-lo,c)/c.sum()) if f[i]>0 else 0.)
    R=len(m.rl); SC=1e4; st=[0]; ix=[]; vl=[]; S_=[]; ix0,v0,st0=m.ix,m.v,m.st
    for a in range(R):
        ix+=ix0[st0[a]:st0[a+1]]; vl+=v0[st0[a]:st0[a+1]]; s1=m.var(0,inf,-1.,0); s2=m.var(0,inf,-1.,0); ix+=[s1,s2]; vl+=[1/SC,-1/SC]; st.append(len(ix)); S_.append((s1,s2))
    m.st,m.ix,m.v=st,ix,vl; h=m.model(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.setOptionValue('time_limit',30.); h.setOptionValue('mip_feasibility_tolerance',1e-7); h.run(); x=h.getSolution().col_value; out=[]
    if h.modelStatusToString(h.getModelStatus())!='Optimal': return None,bv,[h.modelStatusToString(h.getModelStatus())]
    names={}
    for i in m.f: names[m.f[i]]='f%r'%(A[i][1:4],); names[m.z[i]]='z%r'%(A[i][1:4],)
    for k,v in m.inv.items(): names[v]='I%r'%(k,)
    for k,v in m.y.items(): names[v]='y%r'%(k,)
    for q in m.QI: names.update({v:'QI%d%r'%(q,k) for k,v in m.QI[q].items()}); names.update({v:'Qf%d%r'%(q,A[i][1:4]) for i,v in m.Qf[q].items()})
    names.update({v:'w%r'%(k,) for k,v in getattr(m,'thr',{}).items()})
    for a,(s1,s2) in enumerate(S_):
        d=(x[s1]-x[s2])/SC
        if abs(d)>1e-8: out.append((abs(d),'%.2e'%d,m.rl[a],m.ru[a],[(names.get(ix0[k],ix0[k]),round(v0[k],5),round(x[ix0[k]],6)) for k in range(st0[a],st0[a+1])][:9]))
    out.sort(key=lambda q:-q[0]); return -h.getInfo().objective_function_value/SC,bv,out[:show]
def fenchel_add(m):
    import fenchel; fenchel.add(m,cm,os.environ['FEN'])
if __name__=='__main__':
    ST={}; RG=set()
    for fn in sys.argv[3:]:
        L=[json.loads(l) for l in open(fn)]
        RG|={tuple(r['T']) for r in L[1:] if r['T'][0]!=r['T'][1]}
        for r in L[1:]: ST.setdefault(r['T'][0] if r['T'][0]==r['T'][1] else -r['T'][0]-1,{}).setdefault(r['p'],[]).append((r,L[0],fn))
    from check_case import loadsol; pool=[]
    f,z=loadsol(cm,os.environ.get('PT','work/sol/mpbp_21.sol')); f=np.array(f,float); z=[int(round(v)) for v in z]; x,_=point(f,z); print('stored point: transfers',sum(z),'value on the original file %.6f'%obj(x),'violation %.1e'%viol(x),flush=True); g=flows(z,f,6); print('own flows for it',g and round(g[0],6),flush=True); pool.append((obj(x),f,z)); g and pool.append((g[0],g[1],z))
    BEST=[float(os.environ.get('KNOWN','12501.378572'))]; hi=0; seen={}; ok=bad=lost=tiny=0; lateN=0; tried=0; hit=set()
    first=True
    while time.time()-t0<tl:
        if first and pool: todo=[(v,f,z) for v,f,z in pool]; first=False
        else:
            tried+=1; v,f,z=pool[rng.integers(len(pool))]; z=list(z)
            for _ in range(int(rng.integers(1,4))):
                on=[i for i in range(n) if z[i]]; mv=rng.random()
                if mv<float(os.environ.get('PDROP','.25')): z[int(rng.choice(on))]=0
                elif mv<max(.5,float(os.environ.get('PDROP','.25'))+.02): i=int(rng.integers(n)); z[i]=int(A[i][6]>=A[i][5])
                else:
                    i=int(rng.choice(on)); J=[j for j in range(n) if not z[j] and A[j][6]>=A[j][5] and ((A[j][1:3]==A[i][1:3] and abs(A[j][3]-A[i][3])<=2) or (A[j][1]==A[i][1] and A[j][3]==A[i][3]) or (A[j][2]==A[i][2] and A[j][3]==A[i][3]))]
                    if J: z[i]=0; z[int(rng.choice(J))]=1
            if any(z[i] and z[j] for b in cm.B for t in range(cm.T) for i in cm.inA.get((b,t),[]) for j in cm.outA.get((b,t),[])): continue
            g=flows(z,np.array([f[i] if f[i]>0 else 5. if z[i] else 0. for i in range(n)]),6)
            if not g: continue
            todo=[(g[0],g[1],z)]
        for v,f,z in todo:
            if v>12501.4-float(os.environ.get('PWIDE','1500')): pool.append((v,f,z))
            if os.environ.get('TGOAL'): tg=int(os.environ['TGOAL']); pool.sort(key=lambda q:(abs(sum(q[2])-tg),-q[0]))          # towards plans with that many transfers
            else: pool.sort(key=lambda q:-q[0])
            pool=pool[:60]
            f,z,lt=canon(f,z); lateN+=lt; x,H_=point(f,z)
            if x is None or viol(x)>1.5e-7: print('own canonical form not feasible',v,None if x is None else viol(x),flush=True); bad+=1; continue
            v2=obj(x); assert v2>=v-1e-6,(v,v2); T=sum(z); key=(T,round(v2,4))
            if key in seen: continue
            seen[key]=1; tr=ST.get(T) or next((ST[-a_-1] for a_,b_ in RG if a_<=T<=b_),{}); p=''; c=None
            while tr:
                l=tr.get(p,[]); cl=[q for q in l if q[0]['st'] in X.CL]
                if cl: c=cl[-1]; break
                a=[q[0]['ask'] for q in l if q[0].get('ask')]
                if not a:          # second pass: the split nodes are not solved again, the question is seen in the names of the parts below
                    a=[w[len(p):].split()[0].split('=')[0] for w in tr if w.startswith(p+(' ' if p else '')) and w!=p][:1]
                    if not a: break
                k=X.parse(a[-1]+'=0')[0][0]; p=(p+' %s=%d'%(a[-1],answer(k,f,z,H_))).strip()
            hi+=v2>12490.
            if c is not None and v2>c[0]['ub']+1e-3:          # worth more than the proven bound of the closed part it lies in: must not happen
                print('!!! CONTRADICTION: plan worth',v2,'lies in a part closed at',c[0]['ub'],T,p,flush=True)
            if v2>BEST[0]+1e-5: BEST[0]=v2; print('*** BETTER THAN THE KNOWN POINT %.6f'%v2,T,flush=True); np.savez('runs/better_%d.npz'%seed,f=f,z=z,v=v2)
            if c is None: lost+=1; continue
            st,vr=inside(c[0],c[1],f,z,H_); good=st=='Optimal' and vr>v2-.01
            if not good:
                tv_,bv_,ro=rest(c[0],c[1],f,z,H_); print('CHECK EXACTLY',T,'%.3f'%v2,st,'total violation',tv_,'of bounds %.1e'%bv_,'violation on the original file %.1e'%viol(x),ro,flush=True)
                if tv_ is not None and max(tv_,bv_)<2e-6: good=True; tiny+=1
            ok+=good; bad+=not good; hit.add((T,c[0]['p']))
            if not good: print('NOT CONTAINED',T,p,st,vr,v2,flush=True)
    import collections
    print('BEST VALUE BY TRANSFERS',{k:max(v for t,v in seen if t==k) for k in sorted({t for t,_ in seen})})
    print('REVIEW PLANS seed',seed,'plans above 12490:',hi,'tried',tried,'different true plans',len(seen),'contained',ok,'(%d of them only exactly, not in the narrow box)'%tiny,'NOT contained or not feasible',bad,'no closed part yet',lost,'different closed parts',len(hit),'late fillings dropped',lateN,'by transfers',dict(sorted(collections.Counter(k[0] for k in seen).items())),'best %.6f'%max(k[1] for k in seen),'%.0fs'%(time.time()-t0),flush=True)
