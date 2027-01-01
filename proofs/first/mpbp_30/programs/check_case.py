"""control of case30: true points (checked with violation() on the original model, shifted by the earliest-schedule rule) are followed through the question tree with their true answers; at the full depth and at two random depths the point with its on/off decisions and flows must be feasible in the node's model with its true value.
python work/check_case.py NN NPOINTS SEED    env SEC, ORDER DEEP DOWN as case30, TOL"""
import sys,os; sys.path[:0]=['work','.']; os.environ.setdefault('MC','1')
import case30 as C
from check_relax import *
def answers(cm,f,z):
    B1,FT,lim,Lt=C.info(cm); Q=quals(cm); I={b:np.zeros(len(cm.S)) for b in cm.B}; S={}; fill=set(); old={}
    for t in range(cm.T):
        new={b:v.copy() for b,v in I.items()}
        for i,a in enumerate(cm.arcs):
            if a[3]!=t or not z[i]: continue
            b,d=a[1],a[2]; x=np.eye(len(cm.S))[cm.S.index(b)] if b in cm.S else I[b]/max(I[b].sum(),1e-12)
            if d in cm.B: new[d]+=f[i]*x; fill.add((d,t))
            if b in cm.B: new[b]-=f[i]*x
        for b in cm.B:
            if new[b].sum()<1e-6: new[b]=np.zeros(len(cm.S))
            for q,(qs,U) in enumerate(Q):
                if new[b].sum()>1e-6 and (b,t) in fill: old[q,b]=int(np.dot(qs,new[b])/new[b].sum()>lim[q]+1e-7)
                S[q,b,t]=old.get((q,b),0)
        I=new
    out={(a[1],a[3]) for i,a in enumerate(cm.arcs) if z[i] and a[1] in cm.B}
    def ans(k): return str(int(sum(bool(z[i]) for i in C.refs(cm,k[1]))>=k[2])) if k[0]=='D' else str(int(any(S[k[1],b,t-1] for b,t in out if b==k[2]))) if k[0]=='E' else str(int((k[2],k[3]) in out and S[k[1],k[2],k[3]-1] if not (k[2] in B1 and k[3]>max(FT[k[2]])) else any(b==k[2] and t>=k[3] and S[k[1],b,t-1] for b,t in out))) if k[0]=='R' else str(int(k[1:] in fill))
    return ans
def node(cm,A,down,f,z,tol,free=False,vv={},dropq=(),extra=()):
    cm.VV=vv
    m=esc_model(cm,'0' if free else C.spec(cm,A,down),extra)
    if free:
        import fenchel; os.environ.get('FEN') and fenchel.add(m,cm,os.environ['FEN'])
    else: C.fixer(cm,A,dropq)(m)
    cm.VV={}
    if any(z[i] and i not in m.keep for i in range(len(z))): return 'arc missing',None
    for i in m.keep: m.l[m.z[i]]=m.u[m.z[i]]=float(z[i]); m.l[m.f[i]]=max(0.,f[i]-tol) if z[i] else 0.; m.u[m.f[i]]=f[i]+tol if z[i] else 0.
    h=m.model(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.setOptionValue('mip_rel_gap',0.); h.run(); return h.modelStatusToString(h.getModelStatus()),h.getInfo().objective_function_value
def esc_model(cm,sp,extra=()): m=buildc(cm,sp,extra=tuple(extra),th=1e-5); m.const=0.; m.one=m.var(1,1,0.); return m
if __name__=='__main__':
    n,N,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); cm=CM('mpbp_'+n); G=lambda k,d:os.environ.get(k,d); order=G('ORDER','0.5,0.6,1.6,1.5'); deep=[int(v) for v in G('DEEP','10,8').split(',') if v]; down=G('DOWN','mL;m3.45,3.7;|mL;mL;').split('|'); tol=float(G('TOL','1e-5'))
    f,z=loadsol(cm,'work/sol/mpbp_%s.sol'%n); rng=np.random.default_rng(seed); Q=quals(cm); k=bad=0; t0=time.time(); vs=[]; heads={}
    while k<N and time.time()-t0<float(G('SEC','50')):
        x,_,_=cm.recover(f,z); v0,vi=float(objective(cm.P,x)),float(violation(cm.P,x))
        if vi<1e-7:
            f2,z2=shift(cm,f,z); x2,_,_=cm.recover(f2,z2); assert violation(cm.P,x2)<1e-7; an=answers(cm,f2,z2); s=''
            while True:
                q=C.questions(cm,order,deep,s)[1]
                if q is None: break
                s+=an(q)
            heads[s[:4]]=heads.get(s[:4],0)+1
            for L in sorted({len(s),*map(int,rng.integers(0,len(s),2))}):
                st,v=node(cm,C.questions(cm,order,deep,s[:L])[0],down,f2,z2,tol); ok=st=='Optimal' and v>v0-.02
                if not ok: bad+=1; print('NOT CONTAINED',s[:L],st,v,v0,flush=True)
            k+=1; vs.append(v0)
        for _ in range(8):
            kind,free=nbh(cm,z,rng,.22); CC=levels(cm,f,z,Q,rng,2); on=[i for i in range(len(z)) if z[i] and i in free]; no=set(rng.choice(on,min(len(on),1+int(rng.random()<.5)),replace=False).tolist()); zz=[0 if i in no else z[i] for i in range(len(z))]
            try: st,v,f1,z1=solve(cm,Q,CC,zz,free-no,vs[0]*.85,3.,int(rng.integers(1,10**6)),allow=allowed(cm,f,z,Q,CC,rng,3))
            except KeyError: continue
            if v is not None:
                p=polish(cm,f1,z1)
                if p: x=p[2]; f=np.array([x[a[0]] for a in cm.arcs]); z=[round(x[a[4]]) for a in cm.arcs]; break
    print('CHECK mpbp_'+n,'true points',k,'different values',len({round(v,3) for v in vs}),'range %.1f to %.1f'%(min(vs),max(vs)),'first answers',heads,'not contained',bad,flush=True)
