"""lean linear relaxation for mpbp cases with one tank layer, two sources and ONE binding limit L on the share of source 0 (mpbp_33, 34).
state of a tank: amount I and credit s = L*I - (amount of source 0); a filling adds L*x1 - (1-L)*x0; a delivery f from content with credit s takes the credit s*f/I = (L-share)*f >= 0 ("loss") with it.
relaxed: the loss g of a delivery is only bounded from below:  g >= (F/cap)*s - L*(F-f);  left credit <= L*(left amount);  and, for every threshold V, share <= V  =>  g >= (L-V)*f  (on/off variable w = 1: share >= V, can change only while the tank is filled).
the periods after the last supply Ts are one end stage: tank b sells F_b <= I + s/(1-L) if s >= 0; every late period with a minimum delivery costs one transfer.
python work/lean.py NN SECONDS SEED V1,V2,.. [cut=V] [KEY:lo:hi ...] [mc] [v] [near=FILE@K] [off=5,6]     KEY: T S D (all, supplies, deliveries), S6 (up to a period), Ib Ob (into / out of tank b), Yb (periods with filling of tank b), Cd (deliveries to customer d)"""
import sys,time,os; sys.path[:0]=['work','.']
from mass import *
from cls import quals
def data(cm):
    D,P=cm.D,cm.P; assert len(cm.S)==2 and all(b in cm.B for b in cm.B); (qs,U),=quals(cm); assert qs==[1.,0.]; Ts=max(t for s in cm.S for t in range(cm.T) if D.sup[s,t]>0); lim=dict(zip(cm.Dn,U)); L=min(U); assert all(u in(L,1.) for u in U)
    A={(a[1],a[2],a[3]):i for i,a in enumerate(cm.arcs) if a[6]>0 and a[6]>=a[5]}; assert not any(a[1] in cm.B and a[2] in cm.B for a in cm.arcs)
    ext={(d,t):(float(P.lb[j]),float(P.ub[j])) for d in cm.Dn for t in range(cm.T) for j in [[j for j in D.ext.get((d,t),[]) if P.ub[j]>0][0]]}; return dict(Ts=Ts,lim=lim,L=L,A=A,ext=ext)
def build(cm,V=(),mc=False,th=1e-5,extra=(),off=(),only=None,sh=True):
    d_=data(cm); Ts,lim,L,A,ext=(d_[k] for k in('Ts','lim','L','A','ext')); D=cm.D; m=H(); z={};f={};g={}; V=sorted(V); B=[b for b in cm.B if b not in off]; K=1-L
    for (a,b,t),i in sorted(A.items(),key=lambda q:q[1]):
        if t>Ts or a in off or b in off or (a in cm.S and D.sup[a,t]<=0) or (a in cm.B and t<1) or (only is not None and i not in only): continue
        q=cm.arcs[i]; f[i]=m.var(0,q[6],cm.c[i]); z[i]=m.var(0,1,cm.cb[i],1); m.row([(f[i],1),(z[i],-q[6])],-inf,0); m.row([(f[i],1),(z[i],-q[5])],0,inf)
    IN={};OUT={}
    for i in f: a=cm.arcs[i]; IN.setdefault((a[2],a[3]),[]).append(i); OUT.setdefault((a[1],a[3]),[]).append(i)
    y={};I={};s={};w={}
    for b in B:
        for t in range(Ts+1):
            cp=cm.cap[b,t]; y[b,t]=m.var(0,1 if IN.get((b,t)) else 0,0,1); I[b,t]=m.var(0,cp); s[b,t]=m.var(-K*cp,L*cp); m.row([(s[b,t],1),(I[b,t],-L)],-inf,0); m.row([(s[b,t],1),(I[b,t],K)],0,inf)
            for v in V: w[b,t,v]=m.var(0,1,0,1); m.row([(s[b,t],1),(I[b,t],-(L-v)),(w[b,t,v],v*cp)],-inf,v*cp+th)
            for v,v2 in zip(V,V[1:]): m.row([(w[b,t,v2],1),(w[b,t,v],-1)],-inf,0)
            if t:
                for v in V: m.row([(w[b,t,v],1),(w[b,t-1,v],-1),(y[b,t],-1)],-inf,0); m.row([(w[b,t-1,v],1),(w[b,t,v],-1),(y[b,t],-1)],-inf,0)
    for b in B:
        for t in range(Ts+1):
            In=IN.get((b,t),[]); Out=OUT.get((b,t),[]); cp=cm.cap[b,t]; pr=t>0
            for i in In: m.row([(z[i],1),(y[b,t],-1)],-inf,0)
            if In: m.row([(f[i],1) for i in In]+[(y[b,t],-min(cp,sum(cm.arcs[i][6] for i in In)))],-inf,0); m.row([(z[i],1) for i in In]+[(y[b,t],-1)],0,inf)
            for i in Out:
                dd=cm.arcs[i][2]; F=cm.arcs[i][6]; lo=lim[dd]<1; g[i]=m.var(0 if lo else -K*F,L*F); m.row([(g[i],1),(f[i],-L)],-inf,0)
                m.row([(z[i],1),(y[b,t],1)],-inf,1)
                if not lo: m.row([(g[i],1),(f[i],K)],0,inf); continue
                m.row([(s[b,t-1],1),(z[i],-K*cp)],-K*cp-th,inf)
                m.row([(g[i],1),(s[b,t-1],-F/cp),(f[i],-L)],-L*F-th,inf)
                for v in V:
                    m.row([(g[i],1),(f[i],-(L-v)),(w[b,t-1,v],(L-v)*F)],-th,inf)
                    if mc: m.row([(g[i],1),(s[b,t-1],-F/cp),(f[i],-(L-v)),(w[b,t-1,v],-v*F)],-L*F-th,inf)
            if Out: m.row([(f[i],1) for i in Out]+[(y[b,t],cp)],-inf,cp); m.row([(f[i],1) for i in Out]+[(I[b,t-1],-1)],-inf,0)
            if Out: m.row([(s[b,t-1],1),(I[b,t-1],-L)]+[(g[i],-1) for i in Out]+[(f[i],L) for i in Out],-inf,0); m.row([(s[b,t-1],1),(I[b,t-1],K)]+[(g[i],-1) for i in Out]+[(f[i],-K) for i in Out],0,inf)
            m.row([(I[b,t],1)]+([(I[b,t-1],-1)] if pr else [])+[(f[i],-1) for i in In]+[(f[i],1) for i in Out],0,0)
            m.row([(s[b,t],1)]+([(s[b,t-1],-1)] if pr else [])+[(f[i],K if cm.arcs[i][1]==cm.S[0] else -L) for i in In]+[(g[i],1) for i in Out],0,0)
    for a in cm.S:
        for t in range(Ts+1):
            if D.sup[a,t]>0: q=OUT[a,t]; m.row([(f[i],1) for i in q],D.sup[a,t],D.sup[a,t]); m.row([(z[i],1) for i in q],1,inf)
    for d in cm.Dn:
        for t in range(Ts+1):
            q=IN.get((d,t),[]); lo,hi=ext[d,t]
            if q: m.row([(f[i],1) for i in q],lo if lo>0 else -inf,hi)
            if lo>0: m.row([(z[i],1) for i in q],1,inf)
    # end stage
    late=range(Ts+1,cm.T); fx={float(cm.cb[i]) for (a,b,t),i in A.items() if t>Ts and a in cm.B}; assert max(fx)<0; m.F={}; n2=0
    for d in cm.Dn:
        lo=sum(ext[d,t][0] for t in late); hi=sum(ext[d,t][1] for t in late); n2+=sum(ext[d,t][0]>0 for t in late); q=[]
        for b in B:
            pr={float(cm.c[A[b,d,t]]) for t in late}; assert len(pr)==1; pr=pr.pop()
            if pr<=0 and lo<=0: continue
            cp=cm.cap[b,Ts]; F=m.F[b,d]=m.var(0,cp,pr); k=m.var(0,1,0,1); q.append((F,1)); m.row([(F,1),(k,-cp)],-inf,0); assert lim[d]<1
            m.row([(s[b,Ts],1),(k,-K*cp)],-K*cp-th,inf); m.row([(F,1),(I[b,Ts],-1),(s[b,Ts],-1/K)],-inf,th); m.row([(F,1),(I[b,Ts],-1)],-inf,0)
        if q: m.row(q,lo,hi)
    m.var(1,1,max(fx)*n2); m.const=max(fx)*n2
    if sh:      # a delivery that could take place one period earlier does so
        for i in f:
            b,d,t=cm.arcs[i][1:4]
            if b not in B or t<2 or A.get((b,d,t-1)) not in f: continue
            k=A[b,d,t-1]; assert cm.c[i]==cm.c[k] and cm.cb[i]==cm.cb[k] and cm.arcs[i][5:7]==cm.arcs[k][5:7]
            if ext[d,t][0]>0 or ext[d,t-1][1]<ext[d,t][1]: continue
            m.row([(z[i],1),(y[b,t-1],-1)]+[(z[o],-1) for o in IN[d,t-1]],-inf,0)
    S0=set(cm.S)
    for o in extra:
        k,lo,hi=o.split(':'); k,_,te_=k.partition('@'); q=k[1:]; te_=int(te_) if te_ else 999      # KEY@t: only periods up to t
        if k[0]=='Y': X=[y[int(q),t] for t in range(Ts+1) if t<=te_] if int(q) in B else []
        else:
            fn={'T':lambda a:True,'S':lambda a:a[1] in S0,'D':lambda a:a[2] in cm.Dn,'I':lambda a:a[2]==int(q),'O':lambda a:a[1]==int(q),'C':lambda a:a[2]==int(q)}[k[0]]; te=int(q) if q and k[0] in 'TSD' else te_; X=[z[i] for i in z if fn(cm.arcs[i]) and cm.arcs[i][3]<=te]
        m.row([(v,1) for v in X],float(lo),float(hi))
    m.z=z;m.f=f;m.g=g;m.inv=I;m.cr=s;m.y=y;m.w=w; m.keep=list(z); return m
def plan(cm,m,x):
    n=len(cm.arcs); z=[0]*n; f=np.zeros(n)
    for i in m.z: z[i]=int(x[m.z[i]]>.5); f[i]=x[m.f[i]] if z[i] else 0.
    return f,z
def cutrow(h,m,v): h.addRow(v,inf,sum(c!=0 for c in m.c),np.array([j for j,c in enumerate(m.c) if c],np.int32),np.array([c for c in m.c if c]))
if __name__=='__main__':
    n,tl,seed,V=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),[float(v) for v in sys.argv[4].split(',') if v and v!='0']; o=sys.argv[5:]; cm=CM('mpbp_'+n); t0=time.time(); tag=os.environ.get('TAG',str(os.getpid())); vals=[]
    th=float(([q[3:] for q in o if q[:3]=='th=']+['1e-5'])[0]); off=[int(b) for q in o if q[:4]=='off=' for b in q[4:].split(',') if b]; m=build(cm,V,'mc' in o,th,[q for q in o if q.count(':')==2],off); h=m.model()
    for k,v in (('output_flag','v' in o),('time_limit',tl),('random_seed',seed),('threads',1),('mip_rel_gap',2e-5)): h.setOptionValue(k,v)
    for q in o:
        if q[:5]=='near=': fn,k=q[5:].split('@'); z0=np.load(fn)['z']>.5; X=[(m.z[i],-1. if z0[i] else 1.) for i in m.z]; h.addRow(-inf,float(k)-sum(1 for i in m.z if z0[i]),len(X),np.array([j for j,_ in X],np.int32),np.array([c for _,c in X]))
        if q[:4]=='cut=': cutrow(h,m,float(q[4:]))
        if q[:4]=='opt=': k,v=q[4:].split('='); r=h.getOptionValue(k)[1]; h.setOptionValue(k,(v=='true') if isinstance(r,bool) else type(r)(float(v)) if not isinstance(r,str) else v)
    def cb(kind,msg,out,inp,user):
        x=np.array(out.mip_solution)
        if len(x)<len(m.c): return
        f_,z_=plan(cm,m,x); v=float(np.dot(np.array(m.c),x[:len(m.c)])); vals.append(v); np.savez('runs/imp_%s_%s_%03d.npz'%(n,tag,len(vals)),f=f_,z=z_,v=v)
    h.setCallback(cb,None); h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution); h.run(); q=h.getInfo(); st=h.modelStatusToString(h.getModelStatus())
    print('RESULT','mpbp_'+n,sys.argv[4],o,'seed',seed,'cols',len(m.c),'rows',len(m.rl),st,'obj %.4f'%q.objective_function_value,'bound %.4f'%q.mip_dual_bound,'nodes',q.mip_node_count,'%.0fs'%(time.time()-t0),flush=True)
