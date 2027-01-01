"""MILP relaxation (or restriction) of a mpbp instance with quality cells, solved by HiGHS.
python work/cls.py NN SECONDS SEED CELLS [inner] [sh] [T:lo:hi] [cut=V] [start] [v]
CELLS: breakpoints per quality, e.g. 3.25,3.55,4.05  (several qualities separated by /).  A tank content belongs to one cell per quality; the cell can change only while the tank is filled.
relaxation: the quality of every outflow lies in the cell of the tank (true solutions: outflow quality = tank quality, so nothing is lost)
inner:      every outflow carries the UPPER end of the cell, so every solution can be turned into a true solution (qualities only have upper limits)"""
import sys,time,os; sys.path[:0]=['work','.']; MC=int(os.environ.get('MC','0'))
from mass import *
def quals(cm):
    """binding qualities: (source values, customer limits)"""
    Q=[]
    for qs,U,L in cm.q:
        qs=[float(v) for v in qs]; U=[float(u) for u in U]; assert min(qs)>=max(L)-1e-12
        U=[u if u<max(qs)-1e-9 else max(qs) for u in U]
        if any(u<max(qs) for u in U): Q.append((qs,U))
    if len(cm.S)==2:      # two sources: composition is one number; keep the tightest limit in units of the share of source 0
        lim=[1.]*len(cm.Dn)
        for qs,U in Q:
            assert qs[0]>qs[1]
            for d in range(len(cm.Dn)): lim[d]=min(lim[d],(U[d]-qs[1])/(qs[0]-qs[1]))
        Q=[([1.,0.],lim)]
    return Q
def cells(cm,spec):
    """spec: qualities separated by /, layers of tanks by ; (one entry = all layers), breakpoints by , ; L = the customer limits, a value v! = a cell of width 0"""
    if spec=='0': return [],[]        # no quality at all
    Q=quals(cm); C=[]; La=layers(cm); nl=max(La.values())+1
    for (qs,U),s in zip(Q,spec.split('/')):
        w=s.split(';'); w=w*nl if len(w)==1 else w; assert len(w)==nl; K=[]
        for e in w:
            if e[:1]=='m': K.append([(min(qs),max(qs))]); continue
            bp={min(qs),max(qs)}; pt=set()
            for v in e.split(','):
                if v=='L': bp|={u for u in U if u<max(qs)}
                elif v=='P': bp|=set(qs); pt|={v for v in qs if v<max(qs)}
                elif v: bp.add(float(v))
            bp=sorted(bp); K.append([(v,v) for v in sorted(pt)]+list(zip(bp,bp[1:])))
        C.append({b:K[La[b]] for b in cm.B})
    return Q,C
def buildc(cm,spec,inner=False,sh=True,extra=(),only=None,allow=None,pen=0.,th=0.,agg='',ph=False):
    m=H(); D,P,T=cm.D,cm.P,cm.T; E=earliest(cm); Lt=latest(cm); keep=[]; Q,C=cells(cm,spec); nl=max(layers(cm).values())
    if nl==0: Lt={b:T-1 for b in cm.B}
    for i,a in enumerate(cm.arcs):
        s,d,t=a[1],a[2],a[3]
        if a[6]<=0 or a[6]<a[5]: continue
        if s in D.S:
            if D.sup[s,t]>0: keep.append(i)
        elif t>=E[s]+1:
            if d in cm.B and t>Lt[d]: continue
            keep.append(i)
    if only is not None: keep=[i for i in keep if i in only]
    T0=T
    if ph:       # tanks fed only from supplies: after the last supply period Ts no content changes its quality; the later periods become one end stage:
        # every unit earns at most the price of its tank and customer, and every later period with a minimum delivery costs at least one transfer
        assert nl==0; Ts=max(t for s in cm.S for t in range(T) if D.sup[s,t]>0); late=[i for i in keep if cm.arcs[i][3]>Ts]; keep=[i for i in keep if cm.arcs[i][3]<=Ts]; price={}; fx=set()
        for i in late: a=cm.arcs[i]; assert a[1] in cm.B and a[2] in cm.Dn; price.setdefault((a[1],a[2]),set()).add(float(cm.c[i])); fx.add(float(cm.cb[i]))
        assert all(len(v)==1 for v in price.values()) and max(fx)<0; price={k:v.pop() for k,v in price.items()}; T=Ts+1
    f={i:m.var(0,cm.arcs[i][6],cm.c[i],0,'f%d'%i) for i in keep}; z={i:m.var(0,1,cm.cb[i],1,'z%d'%i) for i in keep}; IN={};OUT={}
    for i in keep: a=cm.arcs[i]; IN.setdefault((a[2],a[3]),[]).append(i); OUT.setdefault((a[1],a[3]),[]).append(i)
    y={(b,t):m.var(0,1 if IN.get((b,t)) else 0,0,1,'y') for b in cm.B for t in range(E[b],T)}; I={(b,t):m.var(0,cm.cap[b,t],0,0,'I') for b in cm.B for t in range(E[b],T)}
    for i in keep:
        a=cm.arcs[i]; b,d,t=a[1],a[2],a[3]; m.row([(f[i],1),(z[i],-a[6])],-inf,0); m.row([(f[i],1),(z[i],-a[5])],0,inf)
        if d in cm.B: m.row([(z[i],1),(y[d,t],-1)],-inf,0)
        if b in cm.B: m.row([(z[i],1)]+([(y[b,t],1)] if (b,t) in y else []),-inf,1)
    for s in cm.S:
        for t in range(T):
            if D.sup[s,t]>0: m.row([(f[i],1) for i in OUT[s,t]],D.sup[s,t],D.sup[s,t]); m.row([(z[i],1) for i in OUT[s,t]],1,inf)
    for b in cm.B:
        for t in range(E[b],T):
            In=IN.get((b,t),[]); Out=OUT.get((b,t),[]); pr=t>E[b]; m.row([(I[b,t],1)]+([(I[b,t-1],-1)] if pr else [])+[(f[i],-1) for i in In]+[(f[i],1) for i in Out],0,0)
            if In: m.row([(f[i],1) for i in In]+[(y[b,t],-min(cm.cap[b,t],sum(cm.arcs[i][6] for i in In)))],-inf,0)
            if In and YIN: m.row([(z[i],1) for i in In]+[(y[b,t],-1)],0,inf)          # y = 1 only with a transfer into b: otherwise the earliest-schedule rule below can be avoided
            if Out: m.row([(f[i],1) for i in Out]+[(y[b,t],cm.cap[b,t-1])],-inf,cm.cap[b,t-1]); m.row([(f[i],1) for i in Out]+[(I[b,t-1],-1)],-inf,0)
    for d in cm.Dn:
        for t in range(T):
            j=[j for j in D.ext.get((d,t),[]) if P.ub[j]>0][0]; L=IN.get((d,t),[]); assert P.g.get(j,0)==0
            if L: m.row([(f[i],1) for i in L],P.lb[j] if P.lb[j]>0 else -inf,P.ub[j])
            if P.lb[j]>0: m.row([(z[i],1) for i in L],1,inf)
    m.const=0.
    if ph:
        lo2={d:0. for d in cm.Dn}; hi2={d:0. for d in cm.Dn}; n2=0
        for d in cm.Dn:
            for t in range(T,T0): j=[j for j in D.ext.get((d,t),[]) if P.ub[j]>0][0]; lo2[d]+=float(P.lb[j]); hi2[d]+=float(P.ub[j]); n2+=P.lb[j]>0; assert P.g.get(j,0)==0
        m.F={}; m.w={}
        for (b,d),pr_ in price.items():
            if pr_<=0 and lo2[d]<=0: continue
            m.F[b,d]=m.var(0,cm.cap[b,Ts],pr_,0,'F'); m.w[b,d]=m.var(0,1,0,1,'w'); m.row([(m.F[b,d],1),(m.w[b,d],-cm.cap[b,Ts])],-inf,0)
        for b in cm.B: m.row([(v,1) for (b_,d),v in m.F.items() if b_==b]+[(I[b,Ts],-1)],-inf,0)
        for d in cm.Dn:
            L=[(v,1) for (b,d_),v in m.F.items() if d_==d]
            if L: m.row(L,lo2[d],hi2[d])
        m.const=max(fx)*n2; m.one=m.var(1,1,m.const,0,'one')
    if agg:      # whole numbers of transfers as extra branching variables (sums of on/off variables, nothing is lost):  T all, S fillings, l0,l1.. from tank layer, c = the same up to every period, p = the same in every period
        La=layers(cm); cls_=lambda i:'S' if cm.arcs[i][1] in D.S else 'l%d'%La[cm.arcs[i][1]]; G={}
        for i in keep: G.setdefault(cls_(i),[]).append(i)
        def cnt(L):
            if len(L)>1: v=m.var(0,len(L),0,1,'N'); m.row([(v,1)]+[(z[i],-1) for i in L],0,0)
        if 'T' in agg: cnt(keep)
        for k,L in G.items():
            if 'k' in agg: cnt(L)
            for t in range(T):
                if 'c' in agg and any(cm.arcs[i][3]==t for i in L) and any(cm.arcs[i][3]>t for i in L): cnt([i for i in L if cm.arcs[i][3]<=t])
                if 'p' in agg: cnt([i for i in L if cm.arcs[i][3]==t])
        if 'y' in agg: Y=[v for (b,t),v in y.items() if IN.get((b,t))]; v=m.var(0,len(Y),0,1,'N'); m.row([(v,1)]+[(q,-1) for q in Y],0,0)
    m.cell={}; m.fk={}; m.Qf={}; m.QI={}
    for q,((qs,U),K) in enumerate(zip(Q,C)):
        lo,hi=min(qs),max(qs); KA=K
        c={(b,t):[m.var(0,1 if allow is None or k in allow[q][b,t] else 0,0,1,'c') for k in range(len(KA[b]))] for b in cm.B for t in range(E[b],T)}      # cell of the content at the end of t (free if empty)
        Ik={(b,t):[m.var(0,cm.cap[b,t] if m.u[c[b,t][k]] else 0) for k in range(len(KA[b]))] for b in cm.B for t in range(E[b],T)}; QI={(b,t):m.var(0,(hi-lo)*cm.cap[b,t]) for b in cm.B for t in range(E[b],T)}; Qf={}; fk={}
        for b in cm.B:
            K=KA[b]; nk=len(K)
            for t in range(E[b],T):
                m.row([(v,1) for v in c[b,t]],1,1); m.row([(v,1) for v in Ik[b,t]]+[(I[b,t],-1)],0,0)
                for k in range(nk):
                    if m.u[c[b,t][k]]: m.row([(Ik[b,t][k],1),(c[b,t][k],-cm.cap[b,t])],-inf,0)
                m.row([(QI[b,t],1)]+[(Ik[b,t][k],-(K[k][1]-lo)) for k in range(nk)],0 if inner else -inf,0)      # inner: the content is counted with its level
                if not inner: m.row([(QI[b,t],1)]+[(Ik[b,t][k],-(K[k][0]-lo)) for k in range(nk)],0,inf)
                if t>E[b]:
                    for k in range(nk):
                        if not m.u[c[b,t][k]] and not m.u[c[b,t-1][k]]: continue
                        m.row([(c[b,t][k],1),(c[b,t-1][k],-1),(y[b,t],-1)],-inf,0); m.row([(c[b,t-1][k],1),(c[b,t][k],-1),(y[b,t],-1)],-inf,0)
        for i in keep:
            a=cm.arcs[i]; b,d,t=a[1],a[2],a[3]
            if b not in cm.B: continue
            K=KA[b]; nk=len(K); ku=[k for k in range(nk) if m.u[c[b,t-1][k]]>0 and (pen or d in cm.B or (K[k][1] if inner else K[k][0]+1e-7*(K[k][1]>K[k][0]))<=U[cm.Dn.index(d)]+1e-9)]; fk[i]={k:m.var(0,a[6],-pen*max(0.,K[k][1]-U[cm.Dn.index(d)]) if pen and d in cm.Dn and K[k][1]>U[cm.Dn.index(d)]+1e-6 else 0.) for k in ku}; m.row([(v,1) for v in fk[i].values()]+[(f[i],-1)],0,0)
            for k in ku: m.row([(fk[i][k],1),(c[b,t-1][k],-a[6])],-inf,0)
            if len(ku)<nk: m.row([(z[i],1)]+[(c[b,t-1][k],-1) for k in ku],-inf,0)
            Qf[i]=m.var(0,(hi-lo)*a[6])
            if inner: m.row([(Qf[i],1)]+[(fk[i][k],-(K[k][1]-lo)) for k in ku],0,0)
            else: m.row([(Qf[i],1)]+[(fk[i][k],-(K[k][1]-lo)) for k in ku],-inf,0); m.row([(Qf[i],1)]+[(fk[i][k],-(K[k][0]-lo)) for k in ku],0,inf)
            if not inner and d in cm.Dn and any(K[k][1]>U[cm.Dn.index(d)]+1e-9 for k in ku):      # limit inside a cell: rows on the outflow and on the content of the tank
                u=U[cm.Dn.index(d)]; m.row([(Qf[i],1),(f[i],-(u-lo))],-inf,th); m.row([(QI[b,t-1],1),(I[b,t-1],-(u-lo)),(z[i],(hi-u)*cm.cap[b,t-1])],-inf,(hi-u)*cm.cap[b,t-1]+th)
        for b in cm.B:
            for t in range(E[b],T):
                In=IN.get((b,t),[]); Out=OUT.get((b,t),[]); pr=t>E[b]
                m.row([(QI[b,t],1)]+([(QI[b,t-1],-1)] if pr else [])+[((Qf[i],-1) if i in Qf else (f[i],-(qs[cm.S.index(cm.arcs[i][1])]-lo))) for i in In]+[(Qf[i],1) for i in Out],0,inf if inner else 0)
                if Out and pr:
                    if not inner: m.row([(Qf[i],1) for i in Out]+[(QI[b,t-1],-1)],-inf,0)
                    for k in range(len(KA[b])): L=[(fk[i][k],1) for i in Out if k in fk[i]]; L and m.row(L+[(Ik[b,t-1][k],-1)],-inf,0)
        if ph:      # quality carried by the late deliveries (constant quality of the content after Ts): each customer's late amount respects its limit, all of them come from the content, what stays is not worse than the worst source
            m.QF=getattr(m,'QF',{})
            for b in cm.B:
                Fb=[(v,d) for (b_,d),v in m.F.items() if b_==b]; cp=cm.cap[b,Ts]
                for v,d in Fb:
                    x=m.QF[q,b,d]=m.var(0,(hi-lo)*cp); m.row([(x,1),(v,-(hi-lo))],-inf,0); u=U[cm.Dn.index(d)]
                    if u<hi: m.row([(x,1),(v,-(u-lo))],-inf,th)
                m.row([(m.QF[q,b,d],1) for v,d in Fb]+[(QI[b,Ts],-1)],-inf,0); m.row([(QI[b,Ts],1),(I[b,Ts],-(hi-lo))]+[(m.QF[q,b,d],-1) for v,d in Fb]+[(v,(hi-lo)) for v,d in Fb],-inf,0)
        if ph:      # a tank serves customer d after Ts only if its content respects the limit
            for (b,d),w in m.w.items():
                u=U[cm.Dn.index(d)]; 
                if u<hi: m.row([(QI[b,Ts],1),(I[b,Ts],-(u-lo)),(w,(hi-u)*cm.cap[b,Ts])],-inf,(hi-u)*cm.cap[b,Ts]+th)
        # thresholds written as mV1,V2,..: one on/off variable per tank content (quality at least V / at most V), big-M rows, no extra flow variables
        w_=spec.split('/')[q].split(';'); La=layers(cm); w_=w_*(max(La.values())+1) if len(w_)==1 else w_; m.thr=getattr(m,'thr',{})
        for b in cm.B:
            e=w_[La[b]]; vb=set(getattr(cm,'VV',{}).get((q,b),()))
            if e[:1]!='m' and not vb: continue
            V=sorted((set() if e[:1]!='m' else {u for u in U if u<hi} if e[1:]=='L' else {float(v) for v in e[1:].split(',')})|vb); W={}      # cm.VV: further thresholds of single tanks
            for t in range(E[b],T):
                if not any(IN.get((b,s)) for s in range(E[b],t+1)): continue
                for j,v in enumerate(V):
                    W[t,j]=w=m.var(0,1,0,1,'w'); m.thr[q,b,t,v]=w; cp=cm.cap[b,t]
                    m.row([(QI[b,t],1),(I[b,t],-(v-lo)),(w,-(hi-v)*cp)],-inf,th); m.row([(QI[b,t],1),(I[b,t],-(v-lo)),(w,-(v-lo)*cp)],-(v-lo)*cp-th,inf)
                    if j: m.row([(w,1),(W[t,j-1],-1)],-inf,0)
                    if (t-1,j) in W: m.row([(w,1),(W[t-1,j],-1),(y[b,t],-1)],-inf,0); m.row([(W[t-1,j],1),(w,-1),(y[b,t],-1)],-inf,0)
                    for i in OUT.get((b,t+1),[]):
                        a=cm.arcs[i]; m.row([(Qf[i],1),(f[i],-(v-lo)),(w,-(hi-v)*a[6])],-inf,th); m.row([(Qf[i],1),(f[i],-(v-lo)),(w,-(v-lo)*a[6])],-(v-lo)*a[6]-th,inf)
                        if a[2] in cm.Dn and abs(U[cm.Dn.index(a[2])]-v)<1e-9: m.row([(z[i],1),(w,1)],-inf,1)
                if ph and t==Ts:      # late deliveries lie on the same side of every threshold as the content; McCormick rows with MC
                    g=[lo]+V+[hi]
                    for (b_,d),v_ in m.F.items():
                        if b_!=b: continue
                        x=m.QF[q,b,d]
                        for j,v in enumerate(V): m.row([(x,1),(v_,-(v-lo)),(W[t,j],-(hi-v)*cp)],-inf,th); m.row([(x,1),(v_,-(v-lo)),(W[t,j],-(v-lo)*cp)],-(v-lo)*cp-th,inf)
                        for j in range(len(V)+1) if MC else ():
                            a_,b2=g[j],g[j+1]; de=b2-a_; Mb=cp*(hi-lo); act=([(W[t,j-1],Mb)] if j else [])+([(W[t,j],-Mb)] if j<len(V) else []); r0=Mb if j else 0.
                            m.row([(x,-1),(v_,(a_-lo)+de),(QI[b,t],1.),(I[b,t],-(a_-lo))]+act,-inf,de*cp+r0+th); m.row([(x,1),(v_,-(b2-lo)+de),(QI[b,t],-1.),(I[b,t],(b2-lo))]+act,-inf,de*cp+r0+th)
                if MC or (8,b) in getattr(cm,'VV',{}):      # (key (8,b) of cm.VV: these rows for tank b only) proportional outflow, McCormick rows inside every interval of thresholds (work/README of the session): e*content = p*flow, content <= capacity
                    g=[lo]+V+[hi]
                    for i in OUT.get((b,t+1),[]):
                        F=min(cm.arcs[i][6],cp); R=F/cp; Mb=F*(hi-lo)
                        for j in range(len(V)+1):
                            if j<len(V) and False: continue
                            a_,b_=g[j],g[j+1]; de=b_-a_; act=([(W[t,j-1],Mb)] if j else [])+([(W[t,j],-Mb)] if j<len(V) else []); r0=Mb if j else 0.
                            # Qf-(a-lo)f >= R*(QI-(a-lo)I) - de*(F-f) - Mb*((1-w_j)+w_{j+1})
                            m.row([(Qf[i],-1),(f[i],(a_-lo)+de),(QI[b,t],R),(I[b,t],-R*(a_-lo))]+act,-inf,de*F+r0+th)
                            m.row([(Qf[i],1),(f[i],-(b_-lo)+de),(QI[b,t],-R),(I[b,t],R*(b_-lo))]+act,-inf,de*F+r0+th)
        m.cell[q]=c; m.fk[q]=fk; m.Qf[q]=Qf; m.QI[q]=QI
    if sh:       # earliest-schedule rule as in mpc.py
        AT={(cm.arcs[i][1],cm.arcs[i][2],cm.arcs[i][3]):i for i in keep}
        for (b,d,t),i in AT.items():
            if b not in cm.B or t<1 or (b,d,t-1) not in AT: continue
            k=AT[b,d,t-1]; assert abs(cm.c[i]-cm.c[k])<1e-12 and abs(cm.cb[i]-cm.cb[k])<1e-12 and cm.arcs[i][5]==cm.arcs[k][5] and cm.arcs[i][6]==cm.arcs[k][6]
            if d in cm.B:
                if abs(cm.cap[d,t]-cm.cap[d,t-1])>1e-9: continue
                ex=[z[o] for o in OUT.get((d,t-1),[])]+[z[k]]
            else:
                j=[j for j in D.ext.get((d,t),[]) if P.ub[j]>0][0]; j1=[j for j in D.ext.get((d,t-1),[]) if P.ub[j]>0][0]
                if P.lb[j]>0 or P.g.get(j,0)!=P.g.get(j1,0) or P.ub[j1]<P.ub[j]: continue
                ex=[z[o] for o in IN.get((d,t-1),[])]
            hv=(b,t-1) in y; m.row([(z[i],1)]+([(y[b,t-1],-1)] if hv else [])+[(v,-1) for v in ex],-inf,0 if hv else 1)
    if sh:
        for o in extra:
            k,lo,hi=o.split(':'); lo,hi=float(lo),float(hi)
            fl={'I':lambda a:a[2]==int(k[1:]),'O':lambda a:a[1]==int(k[1:]),'C':lambda a:a[2]==int(k[1:]),'T':lambda a:True,'S':lambda a:a[1] in D.S,'B':lambda a:a[1] in cm.B and a[2] in cm.B,'D':lambda a:a[2] in cm.Dn}[k[0]]; te=int(k[1:]) if k[1:] and k[0] not in 'IOC' else 999      # I7, O7: transfers into, out of tank 7;  C8: deliveries to customer 8 (in the model with one end stage only the periods up to the last supply)
            L=[(z[i],1) for i in keep if fl(cm.arcs[i]) and cm.arcs[i][3]<=te]
            if o[:2]=='T:' and lo==hi and (SLACK or os.environ.get('SLACK')=='1'):          # exactly T transfers -> at most T, but the fixed cost of T is always paid: no plan with T transfers changes its value, and the relaxation need not invent useless transfers to reach the number
                c_={round(float(cm.cb[i]),9) for i in keep}; assert len(c_)==1; L.append((m.var(0,hi,c_.pop()),1))
            m.row(L,lo,hi)
    m.f=f;m.z=z;m.y=y;m.inv=I;m.keep=keep;m.IN=IN;m.OUT=OUT; return m
SLACK=False
YIN=os.environ.get('YIN','1')=='1'
def design(cm,m,x):
    n=len(cm.arcs); z=[0]*n; f=np.zeros(n)
    for i in m.keep: z[i]=int(x[m.z[i]]>.5); f[i]=x[m.f[i]] if z[i] else 0.
    return f,z
if __name__=='__main__':
    n,tl,seed,spec=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; o=sys.argv[5:]; cm=CM('mpbp_'+n); t0=time.time(); ex=[q for q in o if q.count(':')==2]; inner='inner' in o
    if 'info' in o: print(quals(cm),cells(cm,spec)[1])
    TH=float(([q[3:] for q in o if q[:3]=='th=']+['0'])[0]); m=buildc(cm,spec,inner,'nosh' not in o,ex,th=TH,agg=([q[4:] for q in o if q[:4]=='agg=']+[''])[0],ph='ph' in o); h=m.model('lp' in o); h.setOptionValue('output_flag','v' in o); h.setOptionValue('time_limit',tl); h.setOptionValue('random_seed',seed); h.setOptionValue('threads',1); h.setOptionValue('mip_rel_gap',2e-5)
    for q in o:
        if q.startswith('opt='): k,v=q[4:].split('='); r=h.getOptionValue(k)[1]; h.setOptionValue(k,(v=='true') if isinstance(r,bool) else type(r)(float(v)) if not isinstance(r,str) else v)
        if q.startswith('near='):      # at most K changes of the on/off design in FILE:  near=FILE@K
            fn_,k_=q[5:].split('@'); z0=np.load(fn_)['z']>.5; L=[(m.z[i],-1. if z0[i] else 1.) for i in m.keep]; h.addRow(-inf,float(k_)-sum(1 for i in m.keep if z0[i]),len(L),np.array([j for j,_ in L],np.int32),np.array([c for _,c in L]))
        if q.startswith('cut='): h.addRow(float(q[4:]),inf,sum(c!=0 for c in m.c),np.array([j for j,c in enumerate(m.c) if c],np.int32),np.array([c for c in m.c if c]))
    if 'lp' not in o:      # every improving solution is written to runs/imp_NN_*.npz (for topoint.py)
        vals=[]; tag=os.environ.get('TAG','%d'%os.getpid())
        def cb(kind,msg,out,inp,user):
            x=np.array(out.mip_solution)
            if len(x)<len(m.c): return
            f_,z_=design(cm,m,x); v=float(np.dot(np.array(m.c),x[:len(m.c)])); vals.append(v); np.savez('runs/imp_%s_%s_%03d.npz'%(n,tag,len(vals)),f=f_,z=z_,v=v)
        h.setCallback(cb,None); h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution)
    h.run(); q=h.getInfo(); st=h.modelStatusToString(h.getModelStatus())
    print('RESULT','mpbp_'+n,spec,o,'seed',seed,'cols',len(m.c),'rows',len(m.rl),st,'obj %.4f'%q.objective_function_value,'bound %.4f'%(q.mip_dual_bound if 'lp' not in o else q.objective_function_value),'nodes',q.mip_node_count,'%.0fs'%(time.time()-t0),flush=True)
    if 'lp' not in o and h.getSolution().value_valid:
        x=np.array(h.getSolution().col_value); f,z=design(cm,m,x); print('transfers',sum(z)); np.savez('runs/cls_%s_%s_%s.npz'%(n,os.environ.get('TAG',str(seed)),'in' if inner else 'out'),f=f,z=z)
