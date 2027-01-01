"""valid inequalities for one first-layer tank in the periods up to the last supply, from the convex hull over all filling patterns.
gen:  python work/fenchel.py gen NN FILE SECONDS PART/PARTS     collects inequalities at optimal points of the small linear program for many numbers of transfers and contexts (append only)
Each inequality  sum coef * x <= rhs  uses the variables y_t, content I_t, amounts f and on/off z of the transfers into and out of the tank, t <= last supply period.  Its right-hand side is recomputed by a mixed-integer program of the tank alone (rows of the full model for this tank, nothing else): rhs = proved maximum + 1e-6.
add(m,cm,FILE): puts them into a model of buildc"""
import sys,os,time,json,itertools,random; sys.path[:0]=['work','.']
from cls import *
import esc30, case30 as C
def space(m,cm,b,Ts):
    """named variables of tank b: name -> column"""
    X={}
    for t in range(0,Ts+1):
        if (b,t) in m.y and m.IN.get((b,t)): X['y',t]=m.y[b,t]
        if (b,t) in m.inv: X['I',t]=m.inv[b,t]
        for i in m.IN.get((b,t),[])+m.OUT.get((b,t),[]): X['f',i]=m.f[i]; X['z',i]=m.z[i]
    return X
def tank(m,cm,b,Ts,copies):
    """rows of the tank alone.  copies False: one mixed-integer model; True: convex hull (one copy per filling pattern).  returns collector, name -> list of columns"""
    h=H(); X={}; ti=[t for t in range(Ts+1) if m.IN.get((b,t))]; one=lambda n,v:X.setdefault(n,[]).append(v)
    if not copies:
        prev=None; y={t:h.var(0,1,0,1) for t in ti}
        for t in ti: one(('y',t),y[t])
        for t in range(Ts+1):
            if (b,t) not in m.inv: continue
            Lin=[]; Lout=[]
            for i in m.IN.get((b,t),[]): a=cm.arcs[i]; f=h.var(0,a[6]); z=h.var(0,1,0,1); h.row([(f,1),(z,-a[6])],-inf,0); h.row([(f,1),(z,-a[5])],0,inf); h.row([(z,1),(y[t],-1)],-inf,0); one(('f',i),f); one(('z',i),z); Lin.append((f,z))
            if t in y: h.row([(z,1) for f,z in Lin]+[(y[t],-1)],0,inf)
            for i in m.OUT.get((b,t),[]):
                a=cm.arcs[i]; f=h.var(0,a[6]); z=h.var(0,1,0,1); h.row([(f,1),(z,-a[6])],-inf,0); h.row([(f,1),(z,-a[5])],0,inf); one(('f',i),f); one(('z',i),z); Lout.append(f)
                if t in y: h.row([(z,1),(y[t],1)],-inf,1)
            I=h.var(0,cm.cap[b,t]); one(('I',t),I); h.row([(I,1)]+([(prev,-1)] if prev is not None else [])+[(f,-1) for f,z in Lin]+[(f,1) for f in Lout],0,0); prev=I
        return h,X
    P=list(itertools.product((0,1),repeat=len(ti))); lam=[h.var(0,1) for p in P]
    for l,p in zip(lam,P):
        q=dict(zip(ti,p)); prev=None
        for t in ti:
            if q[t]: one(('y',t),l)
        for t in range(Ts+1):
            if (b,t) not in m.inv: continue
            L=m.IN.get((b,t),[]) if q.get(t) else m.OUT.get((b,t),[]); F=[]
            for i in L: a=cm.arcs[i]; f=h.var(0,inf); z=h.var(0,inf); h.row([(f,1),(z,-a[6])],-inf,0); h.row([(f,1),(z,-a[5])],0,inf); h.row([(z,1),(l,-1)],-inf,0); one(('f',i),f); one(('z',i),z); F.append((f,z))
            if q.get(t): h.row([(z,1) for f,z in F]+[(l,-1)],0,inf)
            I=h.var(0,inf); h.row([(I,1),(l,-cm.cap[b,t])],-inf,0); one(('I',t),I); s=-1. if q.get(t) else 1.; h.row([(I,1)]+([(prev,-1)] if prev is not None else [])+[(f,s) for f,z in F],0,0); prev=I
    h.lam=lam; return h,X
class Sep:
    def __init__(s,m,cm,b,Ts):
        s.b=b; s.N=sorted(space(m,cm,b,Ts),key=str); h,X=tank(m,cm,b,Ts,True); s.r0=len(h.rl); s.w={n:(.02 if n[0] in 'fI' else 1.) for n in s.N}
        for n in s.N: p=h.var(0,inf,-s.w[n]); q=h.var(0,inf,-s.w[n]); h.row([(v,1) for v in X.get(n,[])]+[(p,1),(q,-1)],0,0)
        h.row([(l,1) for l in h.lam],1,1); s.h=h.model(True); s.h.setOptionValue('output_flag',False); s.h.setOptionValue('threads',1); g,Y=tank(m,cm,b,Ts,False); s.g=g; s.Y=Y
    def cut(s,x):
        """x: name -> value.  returns (coef dict, rhs, violation) or None"""
        for k,n in enumerate(s.N): s.h.changeRowBounds(s.r0+k,float(x[n]),float(x[n]))
        s.h.run()
        if s.h.modelStatusToString(s.h.getModelStatus())!='Optimal' or -s.h.getInfo().objective_function_value<1e-3: return None
        d=-np.array(s.h.getSolution().row_dual)[s.r0:s.r0+len(s.N)]; M=max(abs(v)/s.w[n] for n,v in zip(s.N,d)); co={n:round(float(v/M),5) for n,v in zip(s.N,d) if abs(v/M)>1e-5}; r=s.rhs(co); v=sum(c*x[n] for n,c in co.items())-r
        return (co,r,v) if v>1e-3 else None
    def rhs(s,co):
        g=s.g; g.c=[0.]*len(g.c)
        for n,c in co.items(): g.c[s.Y[n][0]]=c
        h=g.model(); [h.setOptionValue(k,v) for k,v in (('output_flag',False),('threads',1),('mip_rel_gap',0.),('mip_abs_gap',1e-7))]; h.run(); assert h.modelStatusToString(h.getModelStatus())=='Optimal'; return h.getInfo().mip_dual_bound+1e-6
def load(fn,_c={}):
    if fn not in _c: _c[fn]=[json.loads(l) for l in open(fn)]
    return _c[fn]
def add(m,cm,fn):
    for q in load(fn): b=q['b']; m.row([((m.y[b,k] if n=='y' else m.inv[b,k] if n=='I' else m.f[k] if n=='f' else m.z[k]),c) for n,k,c in q['c']],-inf,q['r'])
if __name__=='__main__':
    n,fn,tl,pt=sys.argv[2],sys.argv[3],float(sys.argv[4]),tuple(map(int,sys.argv[5].split('/'))); cm=CM('mpbp_'+n); t0=time.time(); rng=random.Random(pt[0]); B1,FT,lim,Lt=C.info(cm); Ts=max(max(FT[b]) for b in B1); S=None; pool={}; nc=0
    def context(m,k):
        """forced transfers out of tanks 5 and 6 in some periods, as after answers R"""
        if k%2==0: return ''
        L=[(b,t) for b in (B1 if n!='30' else (5,6)) for t in range(1,Ts) if rng.random()<.2/(1 if n=='30' else 2)]
        for b,t in L: m.row([(m.z[i],1) for i in m.OUT[b,t]],1,inf); m.u[m.y[b,t]]=0.
        return str(L)
    k=0
    while time.time()-t0<tl:
        T=rng.choice(range(*map(int,os.environ.get('TR','41:53').split(':')))); m=esc30.model(cm,'0',['T:%d:%d'%(T,T)]); c=context(m,k); k+=1; own=[]
        if S is None: S=[Sep(m,cm,b,Ts) for b in B1]
        for q in pool.values(): own.append(q)
        h=m.model(True); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); SP={b:space(m,cm,b,Ts) for b in B1}; rows=[]
        def put(q):
            co,r,b=q; X=SP[b]; h.addRow(-1e30,r,len(co),np.array([X[n_] for n_ in co],np.int32),np.array(list(co.values()))); rows.append(q)
        for q in own: put(q)
        nr=len(m.rl); h.run(); v0=h.getInfo().objective_function_value; first=v0
        if h.modelStatusToString(h.getModelStatus())!='Optimal': continue
        for it in range(40):
            x=h.getSolution().col_value; new=0
            for s in S:
                q=s.cut({n_:x[SP[s.b][n_]] for n_ in s.N})
                if q: put((q[0],q[1],s.b)); new+=1
            if not new: break
            h.run(); v=h.getInfo().objective_function_value
            if h.modelStatusToString(h.getModelStatus())!='Optimal' or time.time()-t0>tl: break
            v0=v
        d=np.array(h.getSolution().row_dual)[nr:]
        for q,u in zip(rows,d):
            key=(q[2],json.dumps(sorted((str(a),b_) for a,b_ in q[0].items())))
            if abs(u)>1e-7 and key not in pool: pool[key]=q; nc+=1; open(fn,'a').write(json.dumps(dict(b=q[2],c=[[a[0],a[1],c_] for a,c_ in q[0].items()],r=q[1],T=T,ctx=c))+'\n')
        print('G T',T,c,'bound %.1f -> %.1f'%(first,v0),'rounds',it+1,'pool',len(pool),'%.0fs'%(time.time()-t0),flush=True)
