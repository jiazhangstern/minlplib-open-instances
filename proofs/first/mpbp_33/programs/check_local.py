"""single states against the rows of the model: for every tank and every period a content (empty, minimum, full, random) with a quality at the ends, exactly at or next to a threshold, or random, then either deliveries (minimum, maximum, everything, random) or a filling (random, up to full).  Every row that uses only the variables of this tank in the two periods must hold: this reaches the corners that whole plans seldom touch.
python work/check_local.py 33|34|30|21 STATES_PER_TANK_AND_PERIOD SEED"""
import sys,os,time; sys.path[:0]=['work','.']
import rowfam; rowfam.on()
from cls import *
import cls
from scipy.sparse import csr_matrix
from collections import defaultdict
n,N,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); cm=CM('mpbp_'+n); rng=np.random.default_rng(seed); one=n in('33','34'); Q=quals(cm); St=defaultdict(lambda:[0,0,0,-1e30]); La=layers(cm); nS=len(cm.S); QS=np.array([qs for qs,U in Q]); t0=time.time(); models=0; states=0; bad=set()
def parts(rng,VV,b):
    """composition of a content: a source alone, exactly at (or 1e-6, 1e-3 next to) a threshold on a segment between two compositions, random"""
    k=rng.random()
    if k<.15: return np.eye(nS)[rng.integers(nS)]
    if k<.4: return rng.dirichlet(np.ones(nS))
    q=int(rng.integers(len(Q))); V=VV[q][b]
    if not len(V): return rng.dirichlet(np.ones(nS))
    v=float(rng.choice(V))+float(rng.choice([0.,0.,0.,1e-6,-1e-6,1e-3,-1e-3])); L=[u for u in range(nS) if QS[q][u]<v]; H_=[u for u in range(nS) if QS[q][u]>=v]
    if not L or not H_: return rng.dirichlet(np.ones(nS))
    a=np.zeros(nS); a[rng.choice(L)]=1.; c=np.zeros(nS); w=rng.random(); c[rng.choice(H_)]+=w; c[rng.choice(H_)]+=1-w; qa,qc=QS[q]@a,QS[q]@c; l=(v-qa)/(qc-qa); return (1-l)*a+l*c
def deliver(out,I0,p,ok):
    """amounts of up to three deliveries from content I0"""
    L=[i for i in out if ok(i) and cm.arcs[i][5]<=I0]; f={}; r=I0
    for i in rng.permutation(L)[:int(rng.integers(1,4))]:
        i=int(i); a=cm.arcs[i]; hi=min(a[6],r)
        if hi<a[5]: continue
        f[i]=float(rng.choice([a[5],hi,hi,rng.uniform(a[5],hi)])); r=max(0.,r-f[i])
    return f
def fill(inn,room):
    f={}; r=room
    for i in rng.permutation(inn)[:int(rng.integers(1,4))]:
        i=int(i); a=cm.arcs[i]; hi=min(a[6],r)
        if hi<a[5]: continue
        f[i]=float(rng.choice([a[5],hi,hi,rng.uniform(a[5],hi)])); r=max(0.,r-f[i])
    return f
def run(m,VV,cells=None):
    """cells: for cls.py {(q,b,t): [columns of the content per cell]}"""
    global models,states
    models+=1; src=[rowfam.text(k) for k in m.src[:len(m.rl)]]; M=csr_matrix((m.v,m.ix,m.st),shape=(len(m.rl),len(m.c))); C_=M.tocsc(); IN,OUT=defaultdict(list),defaultdict(list); T=max(t for b,t in m.inv)
    for i in m.z: a=cm.arcs[i]; IN[a[2],a[3]].append(i); OUT[a[1],a[3]].append(i)
    for b in cm.B:
        for t in range(T+1):
            if (b,t) not in m.inv: continue
            col={}; put=lambda name,j:col.setdefault(name,j)
            for s in (t-1,t):
                if (b,s) not in m.inv: continue
                put(('I',s),m.inv[b,s])
                if one:
                    put(('s',s),m.cr[b,s]); [put(('w',0,s,v),m.w[b,s,v]) for v in VV[0][b]]
                else:
                    for q in range(len(Q)):
                        put(('q',q,s),m.QI[q][b,s]); [put(('c',q,s,k),j) for k,j in enumerate(m.cell[q][b,s])]; [put(('Ik',q,s,k),j) for k,j in enumerate(cells[q,b,s])]
                        [put(('w',q,s,v),m.thr[q,b,s,v]) for v in VV[q][b] if (q,b,s,v) in m.thr]
            if (b,t) in m.y: put(('y',),m.y[b,t])
            for i in IN[b,t]+OUT[b,t]:
                put(('z',i),m.z[i]); put(('f',i),m.f[i])
                if one: i in m.g and put(('g',i),m.g[i])
                else:
                    for q in range(len(Q)):
                        if i in m.Qf[q]: put(('Qf',q,i),m.Qf[q][i]); [put(('fk',q,i,k),j) for k,j in m.fk[q][i].items()]
            end=one and t==T
            if end:
                for (b_,d),j in m.F.items():
                    if b_==b: put(('F',d),j); put(('k',d),j+1)
            names=list(col); J=np.array([col[u] for u in names]); pos={u:k for k,u in enumerate(names)}; R=np.unique(C_[:,J].indices); inside=np.isin(M[R].indices,J); cnt=np.diff(M[R].indptr); tot=np.add.reduceat(inside,M[R].indptr[:-1]); R=R[tot==cnt]; W=M[R][:,J]; X=np.zeros((N,len(J))); g=0
            def state(x,s,I,p,wv):
                x[pos['I',s]]=I
                for q in range(len(Q)):
                    v_=float(QS[q]@p); lo=min(QS[q])
                    if one: L=lean.data(cm)['L'] if 'L_' not in globals() else L_; x[pos['s',s]]=(L-p[0])*I
                    else:
                        x[pos['q',q,s]]=(v_-lo)*I; K=m.K[q]; k=next(k for k in range(len(K[b])) if K[b][k][0]-1e-9<=v_<=K[b][k][1]+1e-9); x[pos['c',q,s,k]]=1.; x[pos['Ik',q,s,k]]=I
                    for v in VV[q][b]:
                        if ('w',q,s,v) in pos: x[pos['w',q,s,v]]=wv(q,v,v_)
            for r in range(N):
                x=X[g]; x[:]=0.; cap0=cm.cap[b,t-1] if t else 0.; cap=cm.cap[b,t]; p=parts(rng,VV,b); I0=float(rng.choice([0.,cap0,cap0,cap0,rng.uniform(0,cap0),min(cap0,3.)])) if ('I',t-1) in pos else 0.
                # on the threshold itself both sides are allowed in lean.py (share >= V or <= V); the model of cls.py forbids a customer's limit from the upper side, a plan at the limit counts as below
                rnd=rng.random(); wv=(lambda q,v,u:float(u>v+1e-12 or abs(u-v)<=1e-12 and rnd<.5)) if one else (lambda q,v,u:float(u>v+1e-9))
                if ('I',t-1) in pos: state(x,t-1,I0,p,wv)
                lim=lambda i:cm.arcs[i][2] not in cm.Dn or all(QS[q]@p<=Q[q][1][cm.Dn.index(cm.arcs[i][2])]+1e-12 for q in range(len(Q)))
                if IN[b,t] and (I0<=0 or rng.random()<.4):
                    fi=fill(IN[b,t],cap-I0)
                    if not fi: continue
                    x[pos['y',]]=1.; A=I0*p
                    for i,v in fi.items():
                        s=cm.arcs[i][1]; pi=np.eye(nS)[cm.S.index(s)] if s in cm.S else parts(rng,VV,s); x[pos['z',i]]=1.; x[pos['f',i]]=v; A=A+v*pi
                        for q in range(len(Q)):
                            if ('Qf',q,i) in pos:
                                u=float(QS[q]@pi); x[pos['Qf',q,i]]=(u-min(QS[q]))*v; K=m.K[q][s]; k=next(k for k in range(len(K)) if K[k][0]-1e-9<=u<=K[k][1]+1e-9)
                                if ('fk',q,i,k) in pos: x[pos['fk',q,i,k]]=v
                    I1=float(A.sum()); p1=A/I1
                else:
                    fo=deliver(OUT[b,t],I0,p,lim) if I0>0 else {}; I1=max(0.,I0-sum(fo.values())); p1=p
                    for i,v in fo.items():
                        x[pos['z',i]]=1.; x[pos['f',i]]=v
                        if one: x[pos['g',i]]=(L_-p[0])*v
                        else:
                            for q in range(len(Q)):
                                u=float(QS[q]@p); x[pos['Qf',q,i]]=(u-min(QS[q]))*v; K=m.K[q][b]; k=next(k for k in range(len(K)) if K[k][0]-1e-9<=u<=K[k][1]+1e-9); x[pos['fk',q,i,k]]=v
                state(x,t,I1,p1,wv)
                if end and I1>0:
                    r_=I1
                    for (b_,d) in m.F:
                        if b_==b and p1[0]<=min(L_,Q[0][1][cm.Dn.index(d)])+1e-12 and rng.random()<.7: v=float(rng.choice([r_,rng.uniform(0,r_)])); x[pos['F',d]]=v; x[pos['k',d]]=float(v>0); r_-=v
                g+=1
            if not g or not len(R): continue
            X=X[:g]; states+=g; Y=W@X.T; lo=np.array(m.rl)[R][:,None]; hi=np.array(m.ru)[R][:,None]; e=np.maximum(lo-Y,Y-hi); wb=np.maximum(np.array(m.l)[J]-X,X-np.array(m.u)[J])
            if wb.max()>1e-6: k=np.unravel_index(np.argmax(wb),wb.shape); bad.add(('bound',names[k[1]][0])); print('BOUND',names[k[1]],b,t,wb.max(),flush=True) if len(bad)<5 else None
            nz=(abs(W)@abs(X.T))>1e-9
            for k,r in enumerate(R):
                q=St[src[r]]; q[0]+=g; q[1]+=int(nz[k].sum()); q[2]+=int((e[k]>-1e-4).sum()); w=float(e[k].max())
                if w>q[3]: q[3]=w
                if w>1e-6 and src[r] not in bad: bad.add(src[r]); j=int(np.argmax(e[k])); print('ROW VIOLATED %.2e tank %d period %d  %s'%(w,b,t,src[r]),{names[u]:round(float(X[j,u]),6) for u in range(len(names)) if X[j,u] and u in set(W[k].indices)},flush=True)
if one:
    import lean; L_=lean.data(cm)['L']
    for V in ([[.42,.459],[.42,.45,.456,.4595]] if n=='33' else [[L_-.02],[L_-.03,L_-.01,L_-.001]]): run(lean.build(cm,V,True),[{b:V for b in cm.B}])
else:
    import esc30, tri, case30 as C, ctree as X_
    for rep in range(3):
        cls.MC=int(rep==0); D=X_.LEV.split('#')[0].split('|') if n=='30' else ['mL']*len(Q); VV={}
        for q in range(len(Q)):
            for b in cm.B: VV[q,b]=sorted({round(float(w),6) for w in rng.uniform(min(QS[q])+.01,max(QS[q])-.01,int(rng.integers(0,4)))})
        cm.VV={**{k:v for k,v in VV.items() if v},**{(8,b):[1.] for b in cm.B}}; m=buildc(cm,'/'.join(D),th=1e-5); cm.VV={}
        if nS==3 and len(Q)==2: tri.add(m,cm,only={b:2 for b in cm.B})
        T_={q:{b:sorted({v for (q_,b_,t_,v) in m.thr if q_==q and b_==b}) for b in cm.B} for q in range(len(Q))}
        cells={}; own={j:(b,t) for (b,t),j in m.inv.items()}; byb=defaultdict(list)
        for r,k in enumerate(m.src):          # columns of the content per cell: from the rows  sum of cells = content
            if k[0]=='cls.py' and 'Ik[b,t]]+[(I[b,t],-1)]' in rowfam.text(k): j=m.ix[m.st[r]:m.st[r+1]]; byb[own[j[-1]]].append(j[:-1])
        for (b,t),L in byb.items():
            for q in range(len(Q)): cells[q,b,t]=L[q]
        if rep==0:
            nk={q:{b:len(m.cell[q][b,max(t for b_,t in m.inv if b_==b)]) for b in cm.B} for q in range(len(Q))}; print('cells per tank',nk,'thresholds',{q:sum(map(len,T_[q].values())) for q in T_},flush=True)
        m.K=cls.cells(cm,'/'.join(D))[1]; run(m,T_,cells)
print('CHECK single states mpbp_%s: models %d, states %d, row places tested %d, violated %d'%(n,models,states,len(St),len(bad)),'%.0fs'%(time.time()-t0),flush=True)
for t,q in sorted(St.items()): print('  rows %9d nonzero %9d tight %8d worst %+.1e  %s'%(*q,t))
