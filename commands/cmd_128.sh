# recorded: sporttournament30
cd . && sed -n 80,90p mcut.py | cut -c1-300 && cat > mcbb.py <<'EOF'
"""branch and cut for max-cut (sporttournament): odd-cycle cuts (globally valid), branching y_e in {0,1}; every node bound recomputed from LP multipliers including variable bounds; prune when the bound rounded down to the attainable grid is <= incumbent."""
import sys,time,math; from mcut import *; from fractions import Fraction as Fr
def run(nm,TL):
    P=read(nm); q,s=qubo(P); W,c0,n=graph(q,sorted(P.int)); E=sorted(W); m=len(E); w=np.array([W[e] for e in E]); t0=time.time()
    deg=[[] for _ in range(n)]
    for k,(a,b) in enumerate(E): deg[a].append((b,k));deg[b].append((a,k))
    ptr=np.cumsum([0]+[len(d) for d in deg]); adj=np.array([b for d in deg for b,_ in d],np.int64); eid=np.array([k for d in deg for _,k in d],np.int64)
    X=max([solx(P,d) for d in readsol(nm).values()],key=lambda x:objective(P,x)); inc=objective(P,X); I=sorted(P.int); ev=lambda b:q.get((),0)+sum(c for t,c in q.items() if t and all(b[j]>.5 for j in t))
    assert abs(ev(X)-inc)<1e-7; cs=[Fr(v).limit_denominator(10**6) for t,v in q.items() if t!=() and v]; assert all(abs(float(c)-v)<1e-12 for c,v in zip(cs,[v for t,v in q.items() if t!=() and v])); L=math.lcm(*[c.denominator for c in cs]); g=Fr(math.gcd(*[int(c*L) for c in cs]),L)
    # finer parity: value mod 2g constant?  every x changes the value by multiples of g; test: value(x)-value(0) for single flips and pairs all multiples of 2g
    c_=Fr(q.get((),0)).limit_denominator(10**6); grid=lambda b:float(c_+g*math.floor((Fr(b)-c_)/g+Fr(1,10**7)))
    h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.addVars(m,np.zeros(m),np.ones(m)); h.changeColsCost(m,np.arange(m,dtype=np.int32),-w); rows=[]; seen=set(); print(nm,'nodes',n,'edges',m,'incumbent',inc,'grid step',float(g),flush=True)
    def solve(lo,hi,maxit,tol=1e-4):
        nonlocal rows
        h.changeColsBounds(m,np.arange(m,dtype=np.int32),lo,hi); best=math.inf; last=math.inf; stall=0
        for it in range(maxit):
            h.run(); st=h.getModelStatus()
            if st==highspy.HighsModelStatus.kInfeasible: 
                y=None; return -math.inf,None
            assert st==highspy.HighsModelStatus.kOptimal,st; sol=h.getSolution(); y=np.clip(np.array(sol.col_value),0,1); dual=np.array(sol.row_dual); lam=np.maximum(-dual,0); red=w.copy(); B=c0
            for (idx,sg,r),l in zip(rows,lam):
                if l: red[idx]-=l*sg; B+=l*r
            ub=B+np.where(red>0,red*hi,red*lo).sum(); ub+=1e-10*(abs(B)+np.abs(red).sum()); best=min(best,ub)
            if grid(best)<=inc+1e-9: return best,y
            stall=stall+1 if last-ub<2e-3 else 0; last=min(last,ub)
            if stall>=4: break
            val,out=sep(n,ptr,adj,eid,y,np.arange(n),tol,0); add=0
            for k in np.argsort(val):
                if val[k]>1-tol or add>=max(300,m//4): break
                c=out[k];c=c[c>=0]; e=c//2; f=c%2
                if len(np.unique(e))<len(e): continue
                key=tuple(sorted(c.tolist()))
                if key in seen: continue
                seen.add(key); sg=np.where(f==1,1.,-1.); r=float(f.sum()-1); h.addRow(-1e30,r,len(e),e.astype(np.int32),sg); rows.append((e,sg,r)); add+=1
            if add==0: break
            if len(rows)>8*m:
                act=np.array([sg@y[idx]-r for idx,sg,r in rows]); bad=np.nonzero(act<-1e-3)[0]
                for i in bad: e,sg,_=rows[i]; seen.discard(tuple(sorted((2*e+(sg>0)).tolist())))
                h.deleteRows(len(bad),bad.astype(np.int32)); bs=set(bad.tolist()); rows=[r for i,r in enumerate(rows) if i not in bs]
        return best,y
    cnt=0; worst=-math.inf; st=[(np.zeros(m),np.ones(m),0,math.inf)]; root=None; lastp=time.time()
    while st:
        if time.time()-t0>TL: break
        lo,hi,dep,pb=st.pop(); b,y=solve(lo,hi,400 if dep==0 else 60); b=min(b,pb); cnt+=1
        if root is None: root=b; print('  root bound %.4f grid %.1f rows %d %.0fs'%(b,grid(b),len(rows),time.time()-t0),flush=True)
        if time.time()-lastp>30: lastp=time.time(); print('   nodes %d open %d depth %d bound %.3f %.0fs'%(cnt,len(st),dep,b,time.time()-t0),flush=True)
        if y is None or grid(b)<=inc+1e-9: continue
        fr=np.minimum(y,1-y); fr[lo==hi]=0
        if fr.max()<1e-6:         # integral cut -> feasible point
            col=[-1]*n; col[0]=0; q_=[0]
            while q_:
                a=q_.pop()
                for b_,k in deg[a]:
                    if col[b_]<0: col[b_]=col[a]^int(y[k]>.5); q_.append(b_)
            z=np.zeros(P.n); z[I]=[max(col[i+1],0) for i in range(len(I))]; v=ev(z); print('   integral',v,b)
            if v>inc: inc=v; X=z; print('   NEW incumbent',v)
            if v<b-1e-6 and grid(b)>inc: raise RuntimeError('disconnected?')
            continue
        # strong branching on the 8 most fractional heavy edges (short LPs)
        cand=np.argsort(-fr*(1+np.abs(w)))[:8]; bs=None
        for e in cand:
            v=[]
            for t in (0.,1.):
                l2,h2=lo.copy(),hi.copy(); l2[e]=h2[e]=t; h.changeColsBounds(m,np.arange(m,dtype=np.int32),l2,h2); h.run(); v.append(c0-h.getObjectiveValue() if h.getModelStatus()==highspy.HighsModelStatus.kOptimal else -1e9)
            sc=-max(v)-.2*min(v)
            if bs is None or sc>bs[0]: bs=(sc,e,v)
        e=bs[1]; ch=[]
        for t in (0.,1.): l2,h2=lo.copy(),hi.copy(); l2[e]=h2[e]=t; ch.append((l2,h2,dep+1,b,bs[2][int(t)]))
        ch.sort(key=lambda t:-t[4]); st+= [c[:4] for c in ch]
    ok=not st; dual=inc if ok else grid(max(b for *_,b in st)); print(nm,'DONE' if ok else 'TIME','bound',dual,'incumbent',inc,'nodes',cnt,'%.0fs'%(time.time()-t0),flush=True)
    if ok:
        x=np.zeros(P.n); x[I]=np.round(X[I]); z=[v for v in range(P.n) if v not in P.int][0]; x[z]=inc; r=rec(nm,float(inc),'numeric','branch and cut with odd-cycle cuts, %d nodes, node bounds recomputed from LP multipliers, attainable-value grid %g'%(cnt,float(g)),x=list(x)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
if __name__=='__main__': run(sys.argv[1],float(sys.argv[2]))
EOF
perl -e 'alarm 110; exec @ARGV' .venv/bin/python mcbb.py sporttournament30 95 2>&1 | tail -12
