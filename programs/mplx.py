"""refined per-pattern branch and bound with slot inventories inside campaigns: boxes on demand rates, cycle time and slot lengths"""
from mplrun import *
class Pat2(Pat):
    def __init__(s,I,pat):
        super().__init__(I,pat)
        if not s.ok: return
        L=s.L; K=I.K; n=L.getNumCol(); s.n0=n; s.con=[[any(I_is(pat[u][k],p) for u in I.S2) for k in range(K)] for p in range(3)]; s.amt=[[[] for k in range(K)] for p in range(3)]
        for p in range(3): pass
        # recover amount columns: order of creation: H,dl(K),D(3),M(3),h(3),J(3K), then amounts in (u,k) order
        c=1+K+9+3*K
        for u in range(I.U):
            for k in range(K):
                if not isinstance(pat[u][k],tuple):
                    if u in I.S2: s.amt[pat[u][k]][k].append(c)
                    c+=1
        add=lambda l,u:(L.addVar(l,u),L.getNumCol()-1)[1]; row=lambda l,u,J:(L.addRow(l,u,len(J),np.array(list(J),dtype=np.int32),np.array(list(J.values()),float)),L.getNumRow()-1)[1]
        s.F=[[add(0,inf) for k in range(K)] for p in range(3)]; s.ar={}; s.rows=[]; s.h2=[]; s.gr=[]
        for p in range(3):
            J={s.h[p]:1.}
            for k in range(K):
                if s.con[p][k]:
                    a=add(0,inf); s.ar[p,k]=a; J[a]=-HC; f1,f0=s.F[p][k],s.F[p][k-1]; am={x:-1. for x in s.amt[p][k]}
                    r1=row(0,inf,{f1:1.,f0:-1.,**am,s.dl[k]:1.}); r2=row(-inf,0,{f1:1.,f0:-1.,**am,s.dl[k]:1.}); r3=row(0,inf,{a:1.,f1:-1.,f0:-1.}); r4=row(0,inf,{a:1.,f1:-1.,f0:-1.,s.dl[k]:-1.}); s.rows.append((p,k,r1,r2,r3,r4))
            for g,y in s.g[p]: J[y]=-1.
            s.h2.append(row(0,inf,J))
        # gap runs: F_start >= F_end + d g
        for p in range(3):
            on=s.con[p]; k0=on.index(True); run=[]; i=0
            for q in range(1,K+1):
                k=(k0+q)%K
                if not on[k]: run.append(k)
                elif run: g,y=s.g[p][i]; r=row(0,inf,{s.F[p][run[0]-1]:1.,s.F[p][run[-1]]:-1.,g:-1.,s.D[p]:-1.,s.H:1.}); s.gr.append((p,r,g,i)); run=[]; i+=1
    def setbox(s,box):
        dl,dh,H0,H1,D0,D1=box; L=s.L
        for p,k,r1,r2,r3,r4 in s.rows:
            L.changeCoeff(r1,s.dl[k],dh[p]); L.changeCoeff(r2,s.dl[k],dl[p]); Sm=2*dh[p]*(H1-(H1*dl[p]/s.RR[p] if False else 0)); a=s.ar[p,k]; f1,f0=s.F[p][k],s.F[p][k-1]
            for f in (f1,f0): L.changeCoeff(r3,f,-D0[k]); L.changeCoeff(r4,f,-D1[k])
            L.changeCoeff(r4,s.dl[k],-Sm); L.changeRowBounds(r4,-D1[k]*Sm,inf)
        for p in range(3):
            for g,y in s.g[p]: L.changeCoeff(s.h2[p],y,-HC*dl[p])
            for f in s.F[p]: L.changeColBounds(f,0,dh[p]*H1)
        for p,r,g,i in s.gr: gm=s.gmin[p][i]; c=gm/H1; L.changeCoeff(r,g,-dl[p]); L.changeCoeff(r,s.D[p],-c); L.changeCoeff(r,s.H,c*dl[p])
        for k in range(s.I.K): L.changeColBounds(s.dl[k],D0[k],D1[k])
    def viol(s,x,box):
        """true minus relaxed holding by source"""
        out=[]
        for p in range(3):
            d=x[s.D[p]]/x[s.H]; e=0.
            for k in range(s.I.K):
                if s.con[p][k]: S_=x[s.F[p][k]]+x[s.F[p][k-1]]; out.append((HC*(S_*x[s.dl[k]]-x[s.ar[p,k]]),'dl',k,p))
            out.append((HC*sum((d-box[0][p])*x[g]**2+d*0 for g,y in s.g[p])+HC*(box[1][p]-box[0][p])*sum(x[s.dl[k]] for k in range(s.I.K) if s.con[p][k])*x[s.H]*.5,'d',p,p))
        return out
def solve2(I,pat,lam,maxn=20000,want=False):
    m=Pat2(I,pat)
    if not m.ok: return 'infeasible',0,0,None
    K=I.K; dh=[min(sum(I.rate[u,p] for u in I.S2)*.98,m.RR[p]*.98) for p in range(3)]; D0=[max([I.tt[u][pat[u][k]] for u in range(I.U) if isinstance(pat[u][k],tuple)]+[0.]) for k in range(K)]; D1=[I.H1]*K; st=[(0.,(list(DM),dh,I.H0,I.H1,D0,D1))]; n=0; import heapq; cnt=0; st=[(-1e18,0,st[0][1])]; top=None
    while st:
        pv,_,b=heapq.heappop(st); m.setbox(b); v,x=m.bound(lam,b[:4]); n+=1
        if v<=0 or x is None: continue
        if n>=maxn: return 'limit',max(v,-pv),n,x
        V=m.viol(x,b); big=max(V,key=lambda a:a[0]); tot=sum(max(a[0],0) for a in V)
        if tot<1e-6*lam*x[m.H]*.2: return 'open',v,n,x
        dl,du,H0,H1,D0,D1=b
        if (H1-H0)>.25*H1: c=.5*(H0+H1); ch=[(dl,du,H0,c,D0,[min(t,c) for t in D1]),(dl,du,c,H1,D0,D1)]
        elif big[1]=='dl': 
            k=big[2]; w=D1[k]-D0[k]; c=min(max(x[m.dl[k]],D0[k]+.2*w),D1[k]-.2*w); A=list(D1);A[k]=c;B=list(D0);B[k]=c; ch=[(dl,du,H0,H1,D0,A),(dl,du,H0,H1,B,D1)]
        else: p=big[2]; w=du[p]-dl[p]; c=min(max(x[m.D[p]]/x[m.H],dl[p]+.2*w),du[p]-.2*w); A=list(du);A[p]=c;B=list(dl);B[p]=c; ch=[(dl,A,H0,H1,D0,D1),(B,du,H0,H1,D0,D1)]
        for c in ch: cnt+=1; heapq.heappush(st,(-v,cnt,c))
    return 'pruned',0,n,None
def w2(a): nm,p,lam,mx=a; t=time.time(); r=solve2(Inst(nm),p,lam,mx); return r[0],r[1],r[2],p,None if r[3] is None else (r[3][0],[float(r[3][1+j]) for j in range(Inst(nm).K)]),time.time()-t
if __name__=='__main__':
    nm,f,mx,np_=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); LV={'multiplants_stg1':355.086638664495,'multiplants_stg1a':390.965522260765,'multiplants_stg1b':471.749646364385}; lam=LV[nm]*f; O=pickle.load(open('runs/op/%s_open.pkl'%nm,'rb')); O=O[:int(sys.argv[5])] if len(sys.argv)>5 else O; t=time.time(); res=[]; c={}
    with mp.Pool(np_) as po:
        for r in po.imap(w2,[(nm,o[1],lam,mx) for o in O]): res.append(r); c[r[0]]=c.get(r[0],0)+1; (r[0]!='pruned' or len(O)<40) and print(r[0],'%.4f'%r[1],'nodes',r[2],'%.1fs'%r[5],str(r[3])[:180],flush=True)
    pickle.dump(res,open('runs/op/%s_x.pkl'%nm,'wb')); print(nm,'threshold %.5f'%lam,c,'nodes',sum(r[2] for r in res),'%.0fs'%(time.time()-t))
