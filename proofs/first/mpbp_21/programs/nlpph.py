"""best flows of an early plan of cases 33/34 in the model with an end stage (Ipopt, limits softened by a price first), then the late deliveries by a small MILP and a check on the original model.
python work/nlpph.py NN FILES.npz..."""
import sys; sys.path[:0]=['work','.']
from nlpfix import *
def nlpph(cm,f0,z,starts=3,seed=0,rho=3000.,tl=10.):
    D,P=cm.D,cm.P; (qs,U),=quals(cm); lo,hi=min(qs),max(qs); Ts=max(t for s in cm.S for t in range(cm.T) if D.sup[s,t]>0); on=[i for i in range(len(z)) if z[i] and cm.arcs[i][3]<=Ts]; IN={};OUT={}
    for i in on: a=cm.arcs[i]; IN.setdefault((a[2],a[3]),[]).append(i); OUT.setdefault((a[1],a[3]),[]).append(i)
    X=[];lx=[];ux=[];x0=[];G=[];lg=[];ug=[];obj=0
    def var(l,u,v): s=ca.SX.sym('x%d'%len(X)); X.append(s); lx.append(l); ux.append(u); x0.append(min(max(v,l),u)); return s
    def con(e,l,u): G.append(e); lg.append(l); ug.append(u)
    F={i:var(cm.arcs[i][5],cm.arcs[i][6],f0[i]) for i in on}; obj=sum(cm.c[i]*F[i] for i in on)+sum(cm.cb[i] for i in on); sl=0; ff=np.where(np.array([1 if i in F else 0 for i in range(len(z))])>0,f0,0.); x_,A,g=cm.recover(ff,[1 if i in F else 0 for i in range(len(z))]); I={};q={}
    for b in cm.B:
        for t in range(Ts+1):
            In=IN.get((b,t),[]);Out=OUT.get((b,t),[])
            if not In and not Out: I[b,t]=I.get((b,t-1),0.); q[b,t]=q.get((b,t-1)); continue
            am=float(A[b,t].sum()); I[b,t]=var(0.,cm.cap[b,t],am); con(I[b,t]-I.get((b,t-1),0.)-sum(F[i] for i in In)+sum(F[i] for i in Out),0.,0.)
            if not In: q[b,t]=q[b,t-1]; continue
            q[b,t]=var(lo,hi,float(np.dot(qs,A[b,t])/am) if am>1e-6 else hi); q0=q.get((b,t-1)); con(q[b,t]*I[b,t]-(q0*I[b,t-1] if q0 is not None else 0.)-sum(F[i]*qs[cm.S.index(cm.arcs[i][1])] for i in In),0.,ca.inf)
    for i in on:
        a=cm.arcs[i]
        if a[2] in cm.Dn and U[cm.Dn.index(a[2])]<hi: s=var(0.,1.,0.); sl+=s; con(q[a[1],a[3]-1]-s,-ca.inf,U[cm.Dn.index(a[2])])
    for s in cm.S:
        for t in range(Ts+1):
            if D.sup[s,t]>0: con(sum(F[i] for i in OUT[s,t]),D.sup[s,t],D.sup[s,t])
    lo2={d:0. for d in cm.Dn}; hi2=dict(lo2); n2=0; E={}
    for d in cm.Dn:
        for t in range(cm.T):
            j=[j for j in D.ext.get((d,t),[]) if P.ub[j]>0][0]
            if t<=Ts:
                if IN.get((d,t)): con(sum(F[i] for i in IN[d,t]),0.,float(P.ub[j]))
            else: lo2[d]+=float(P.lb[j]); hi2[d]+=float(P.ub[j]); n2+=P.lb[j]>0
    AT={(a[1],a[2]):cm.c[i] for i,a in enumerate(cm.arcs) if a[3]>Ts}
    for b in cm.B:
        L=[]
        for d in cm.Dn:
            if AT[b,d]<=0 and lo2[d]<=0 or q.get((b,Ts)) is None: continue
            u=U[cm.Dn.index(d)]; e=E[b,d]=var(0.,cm.cap[b,Ts],0.); L.append(e); obj+=AT[b,d]*e
            if u<hi: con(e*(q[b,Ts]-u),-ca.inf,1e-7)
        if L: con(sum(L)-I[b,Ts],-ca.inf,0.)
    for d in cm.Dn:
        L=[v for (b,d_),v in E.items() if d_==d]
        if L: con(sum(L),lo2[d],hi2[d])
    const=n2*max(float(cm.cb[i]) for i,a in enumerate(cm.arcs) if a[3]>Ts)
    S=ca.nlpsol('s','ipopt',dict(x=ca.vertcat(*X),f=-(obj-rho*sl),g=ca.vertcat(*G)),{'print_time':0,'ipopt.print_level':0,'ipopt.sb':'yes','ipopt.tol':1e-8,'ipopt.max_iter':800,'ipopt.max_wall_time':tl}); rng=np.random.default_rng(seed); x0=np.array(x0); lx=np.array(lx); ux=np.array(ux); best=None; sf=ca.Function('s',[ca.vertcat(*X)],[sl])
    for r in range(starts):
        w=x0 if r==0 else np.clip(x0*(1+.4*rng.standard_normal(len(x0)))+(ux-lx)*.05*rng.random(len(x0)),lx,ux); s=S(x0=w,lbx=lx,ubx=ux,lbg=lg,ubg=ug); st=S.stats()['return_status']
        if not S.stats()['success'] and st!='Solved_To_Acceptable_Level': continue
        x=np.array(s['x']).ravel(); v=-float(s['f'])+const; e=float(sf(x)); fe=np.zeros(len(z))
        for k,i in enumerate(on): fe[i]=x[k]
        if best is None or v>best[0]: best=(v,e,fe)
    return best
def full(cm,f0,z,starts=3,seed=0,floor=-1e9):
    """(value in the end-stage model, sum of excess qualities, true point or None)"""
    r=nlpph(cm,f0,z,starts,seed)
    if r is not None and r[1]>1e-6 and r[0]>=floor: r=nlpph(cm,f0,z,starts,seed,3e4) or r      # the price of the limits was too low (it is above 3000 in case 34)
    if r is None: return None
    if r[1]>1e-6 or r[0]<floor: return r[0],r[1],None
    ze=[1 if v>0 else 0 for v in r[2]]; q=addlate(cm,r[2],ze,0.,10.,True)
    if q[2] is None: return r[0],r[1],None
    p=nlp(cm,q[2],q[3],1,0,mg=1e-9); return r[0],r[1],polish(cm,p[1] if p else q[2],q[3])
if __name__=='__main__':
    n=sys.argv[1]; cm=CM('mpbp_'+n); best=float(open('work/sol/mpbp_%s.sol'%n).readline().split()[1])
    for fn in sys.argv[2:]:
        q=np.load(fn); z=[int(v>.5) for v in q['z']]; t0=time.time(); r=full(cm,q['f'],z,5); print(fn,'end-stage value %.3f excess %.2e'%r[:2] if r else r,'true',r and r[2] and r[2][:2],'%.1fs'%(time.time()-t0),flush=True)
        if r and r[2] and r[2][0]>best+1e-6: x=r[2][2]; best=finish(cm,np.array([x[a[0]] for a in cm.arcs]),[round(x[a[4]]) for a in cm.arcs],None,best,'nlpph')
