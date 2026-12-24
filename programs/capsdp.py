"""Reactive-compensation planning (deb*, var_con*): W=v v^H lifting per network copy, one PSD block each, binaries by branch and bound.  Lower bounds = Clarabel dual objective."""
import sys,time,math,heapq,numpy as np,scipy.sparse as sp,clarabel; from pf2 import texp; from nl import *; from show import solx
import networkx as nx; r2=math.sqrt(2); SC=100.; BOX=10.      # every lifted quantity is assumed to be at most 10 in size (per unit); largest value seen in a relaxation is about 3
class M:
    def __init__(s,nm):
        P=s.P=read(nm); s.nm=nm; T=[]; soc=[]
        for k in range(P.m):
            e=P.con[k]; t={}
            if e and e[0]!='n':
                try: t=texp(e,P)
                except ValueError: soc.append(k); T.append(None); continue
            elif e and float(e[1]): t={():float(e[1])}
            for j,c in P.J[k].items():
                if c: t[(j,)]=t.get((j,),0)+c
            T.append({a:c for a,c in t.items() if c})
        V=sorted({a for p in T if p for t in p if any(isinstance(b,tuple) for b in t) for a in t if not isinstance(a,tuple)}|{t[0] for p in T if p for t in p if len(t)==2 and t[0]==t[1]}); TH=sorted({b for p in T if p for t in p for a in t if isinstance(a,tuple) for b in a[1:]}); assert len(V)==len(TH),(len(V),len(TH)); th2v=dict(zip(TH,V)); g=nx.Graph(); g.add_nodes_from(V)
        for p in T:
            for t in p or {}:
                tr=[a for a in t if isinstance(a,tuple)]
                if tr: assert len(tr)==1 and len(t)==3; vs=sorted(a for a in t if not isinstance(a,tuple)); assert sorted(th2v[b] for b in tr[0][1:])==vs,('pairing',t); g.add_edge(*vs)
        s.V=V; s.blocks=[sorted(c) for c in nx.connected_components(g)]; pos={v:(b,i) for b,c in enumerate(s.blocks) for i,v in enumerate(c)}; S=set(V)|set(TH); s.y=[j for j in range(P.n) if j not in S]; s.col={j:i for i,j in enumerate(s.y)}; n=len(s.y); s.off=[]
        for c in s.blocks: s.off.append(n); n+=len(c)**2
        s.n=n
        def R(b,i,j): i,j=min(i,j),max(i,j); N=len(s.blocks[b]); return s.off[b]+i*N-i*(i-1)//2+(j-i)
        def I(b,i,j): N=len(s.blocks[b]); return s.off[b]+N*(N+1)//2+i*(N-1)-i*(i-1)//2+(j-i-1)      # i<j, Im of v_i v_j e^{i(th_i-th_j)}
        s.R,s.I=R,I; E=[];Eb=[];G=[];Gb=[]
        def add(row,l,u):
            if l==u: E.append(row);Eb.append(u);return
            if u<1e19: G.append(row);Gb.append(u)
            if l>-1e19: G.append({k:-c for k,c in row.items()});Gb.append(-l)
        s.unl=0
        for k,p in enumerate(T):
            if p is None: continue
            row={};c0=0.; q=set()
            for t,c in p.items():
                if t==(): c0+=c; continue
                if len(t)==1:
                    if t[0] in S: q.add(t[0]); continue
                    a=s.col[t[0]]
                elif len(t)==2: assert t[0]==t[1] and t[0] in pos,t; b,i=pos[t[0]]; a=R(b,i,i)
                else:
                    tr=[a for a in t if isinstance(a,tuple)][0]; (b,i),(b2,j)=pos[th2v[tr[1]]],pos[th2v[tr[2]]]; assert b==b2
                    if tr[0]=='c': a=R(b,i,j)
                    else: a=I(b,min(i,j),max(i,j)); c=c if i<j else -c
                row[a]=row.get(a,0)+c
            if q: assert len(p)==1 or q<=set(TH),('linear voltage',k,p); continue
            add(row,P.cl[k]-c0,P.cu[k]-c0)
        for j in s.y: add({s.col[j]:1.},P.lb[j],P.ub[j])
        for v in V:
            l,u=P.lb[v],P.ub[v]; b,i=pos[v]; a=R(b,i,i); add({a:1.},l*l if l>0 else 0.,u*u if (l>=0 and u<1e10) else (max(l*l,u*u) if u<1e10 and l>-1e10 else 1e20))
        s.soc=[]
        for k in soc:         # -sqrt(a^2+b^2+e)+c*z = r   ->  ||(a,b,sqrt e)|| <= c*z-r
            e=P.con[k]; assert e[0]=='neg' and e[1][0]=='sqrt' and P.cl[k]==P.cu[k],e; A=e[1][1]; assert A[0]=='+' ; sq=[];e0=0.
            for t in A[1:]:
                if t[0]=='n': e0=float(t[1])
                else: assert t[0]=='^' and t[1][0]=='v' and float(t[2][1])==2; sq.append(s.col[t[1][1]])
            z=[(j,c) for j,c in P.J[k].items() if c]; assert len(z)==1 and z[0][1]>0; s.soc.append((s.col[z[0][0]],z[0][1],P.cl[k],sq,math.sqrt(e0)))
        s.c=np.zeros(n); og=P.g if isinstance(P.g,dict) else {j:c for j,c in enumerate(P.g) if c}
        for j,c in og.items():
            if c: s.c[s.col[j]]=c
        s.bin=[s.col[j] for j in P.int]; s.E,s.Eb,s.G,s.Gb=E,Eb,G,Gb; s.build()
    def build(s):
        rows=s.E+s.G; r=[];c=[];d=[]; b=list(s.Eb)+list(s.Gb)
        for k,q in enumerate(rows): r+=[k]*len(q); c+=q.keys(); d+=q.values()
        m=len(rows); s.nb=m; 
        for x in s.bin: r+=[m,m+1]; c+=[x,x]; d+=[1.,-1.]; b+=[1.,0.]; m+=2         # branching bounds, rhs edited per node
        cones=[clarabel.ZeroConeT(len(s.E)),clarabel.NonnegativeConeT(m-len(s.E))]
        for z,cz,rh,sq,e in s.soc: r+=[m]+[m+1+i for i in range(len(sq))]; c+=[z]+sq; d+=[-cz]+[-1.]*len(sq); b+=[-rh]+[0.]*len(sq)+[e]; m+=len(sq)+2; cones.append(clarabel.SecondOrderConeT(len(sq)+2))
        for bl,B in enumerate(s.blocks):
            N=len(B); k=0
            for j in range(2*N):
                for i in range(j+1):
                    w=1. if i==j else r2; a,bb=i%N,j%N
                    if (i<N)==(j<N): r.append(m+k);c.append(s.R(bl,a,bb));d.append(-w)
                    elif a!=bb: # upper-right block = -Im
                        q=s.I(bl,min(a,bb),max(a,bb)); r.append(m+k);c.append(q);d.append(w if a<bb else -w)
                    k+=1
            b+=[0.]*k; m+=k; cones.append(clarabel.PSDTriangleConeT(2*N))
        s.A=sp.csc_matrix((d,(r,c)),shape=(m,s.n)); s.b=np.array(b,float); s.cones=cones
    def solve(s,fix={}):
        b=s.b.copy()
        for i,x in enumerate(s.bin):
            if x in fix: b[s.nb+2*i]=fix[x]; b[s.nb+2*i+1]=-fix[x]
        best=(-np.inf,None,'fail')
        for kw in (dict(static_regularization_constant=1e-7,equilibrate_max_iter=50),dict(static_regularization_constant=1e-6,equilibrate_max_iter=50),{}):
            o=clarabel.DefaultSettings(); o.verbose=False; o.max_threads=1; o.max_iter=150
            for k,v in kw.items(): setattr(o,k,v)
            q=clarabel.DefaultSolver(sp.csc_matrix((s.n,s.n)),s.c/SC,s.A,b,s.cones,o).solve(); st=str(q.status)
            if st in('PrimalInfeasible','AlmostPrimalInfeasible'):      # accept only a certificate that survives recomputation: -b.z - BOX*|A'z| > 0 after projection on the dual cone
                z=np.array(q.z); 
                if np.isfinite(z).all():
                    z=z/max(abs(z).max(),1e-300); c_=s.c; s.c=np.zeros(s.n); mg=s.lower(z,b)/SC; s.c=c_; s.mg=mg
                    if mg>0: return np.inf,None,st
                s.badcert=getattr(s,'badcert',0)+1; continue
            z=np.array(q.z); x=np.array(q.x)
            if not np.isfinite(z).all(): continue
            v=s.lower(z,b)
            if v>best[0]: best=(v,x,st)
            if st in('Solved','AlmostSolved'): break
        return best
    def lower(s,z,b):
        """bound re-derived from z alone: project z on the dual cone, then pay for the residual c+A'z with |x|<=BOX"""
        z=z.copy(); k=0
        for cn in s.cones:
            t=type(cn).__name__; d=cn.dim if hasattr(cn,'dim') else None
            if t.startswith('Zero'): k+=d
            elif t.startswith('Nonneg'): z[k:k+d]=np.maximum(z[k:k+d],0); k+=d
            elif t.startswith('Second'): z[k]=max(z[k],np.linalg.norm(z[k+1:k+d])); k+=d
            else:
                n=cn.dim; L_=n*(n+1)//2; S=np.zeros((n,n)); ju,iu=np.tril_indices(n); S[iu,ju]=z[k:k+L_]; S=np.where(np.eye(n)>0,S,S/r2); S=np.triu(S)+np.triu(S,1).T; w,Q=np.linalg.eigh(S)
                if w[0]<0: S=(Q*np.maximum(w,0))@Q.T; z[k:k+L_]=np.where(iu==ju,S[iu,ju],S[iu,ju]*r2)
                k+=L_
        assert k==len(z); r=s.c/SC+s.A.T@z; s.res=abs(r).sum(); bx=getattr(s,'box',None); return SC*(-(b@z)-(BOX*abs(r).sum() if bx is None else float(abs(r)@bx)))
def _init(nm): global m_; m_=M(nm)
def _job(a): return m_.solve(a)
if __name__=='__main__':
    import multiprocessing as mp
    nm=sys.argv[1]; TL=float(sys.argv[2]); NW=int(sys.argv[3]) if len(sys.argv)>3 else 1; t0=time.time(); m=M(nm); X=min([solx(m.P,z) for z in readsol(nm).values()],key=lambda x:objective(m.P,x)); UB=objective(m.P,X); thr=UB*(1-9e-5); print(nm,'blocks',[len(b) for b in m.blocks],'vars',m.n,'binaries',len(m.bin),'soc rows',len(m.soc),'UB',UB,'violation',violation(m.P,X),flush=True)
    lst={i:round(X[m.y[i]]) for i in m.bin}; v,x,st=m.solve(lst); print(' relaxation with listed binaries',v,st,'residual %.1e'%m.res,'%.1fs'%(time.time()-t0)); assert v<=UB*(1+1e-6)
    v,x,st=m.solve(); print(' root',v,st,'residual %.1e'%m.res,'%.1fs'%(time.time()-t0),flush=True); H=[(v,0,{},x)]; k=0; nd=1; done=np.inf; pr=time.time(); pool=mp.get_context('fork').Pool(NW,_init,(nm,)); leaves=[]
    while H and H[0][0]<thr and time.time()-t0<TL:
        J=[];par=[]
        while H and H[0][0]<thr and len(J)<2*NW:
            v,_,fx,x=heapq.heappop(H); f=[(abs(x[i]-.5),i) for i in m.bin if i not in fx] if x is not None else [(0,i) for i in m.bin if i not in fx]
            if not f: done=min(done,v); leaves.append((v,sorted(i for i in fx if fx[i]>.5))); continue
            fr=[t for t in f if t[0]<.5-1e-6] or f; i=min(fr)[1]
            for a in (0.,1.): J.append({**fx,i:a}); par.append(v)
        for fx,v,(w,y,st) in zip(J,par,pool.map(_job,J,chunksize=1)): nd+=1; k+=1; w=max(w,v); (w<np.inf) and heapq.heappush(H,(w,k,fx,y))
        if time.time()-pr>15: pr=time.time(); print('  nodes',nd,'open',len(H),'bound',min(done,H[0][0]) if H else done,'full leaves below threshold',len(leaves),'%.0fs'%(pr-t0),flush=True)
    lb=min(done,H[0][0] if H else np.inf); print('FINAL',nm,'bound',lb,'UB',UB,'rel gap %.2e'%((UB-lb)/UB),'nodes',nd,'open',len(H),'leaves',[(round(v,5),[m.P.vn[m.y[i]] for i in q]) for v,q in sorted(leaves)[:12]],'%.0fs'%(time.time()-t0))
