"""proof driver for waterful2 with one diameter per pipe. A range of s1 is closed when the relaxation (wfo.omodel) has no design at cost <= LIM.
Relaxed designs below LIM are evaluated exactly (diameters fixed) and cut off by flow breakpoints where the loss secant is loose. python wfod.py seconds workers tag [resume]"""
import os,sys,pickle,time; import multiprocessing as mp; from wfo import *; import casadi as ca
def exact(use,q0,H0,s0):
    """local solve of the true model for a fixed layout and fixed diameters; use: [(arc,diameter)]"""
    n=len(use); q=ca.SX.sym('q',n); H=ca.SX.sym('H',8); s=ca.SX.sym('s',2); g=[s[0]+s[1]-TD]; lg=[0]; ug=[0]; bal=[0]*8; f=2.*s[0]+1.7*s[1]+10.2*(s[0]*(H[0]-H0_[0])+s[1]*(H[1]-H0_[1]))+sum(c[a,e] for a,e in use)
    for k,(a,e) in enumerate(use): i,j=ARC[a]; bal[j]+=q[k]; bal[i]-=q[k]; g.append(H[i]-H[j]-r[a,e]*q[k]**2); lg.append(0); ug.append(0)
    for i in range(8): g.append(bal[i]+(s[i] if i<2 else 0)-D[i]); lg.append(0); ug.append(0)
    for i in range(8):
        for j in range(i): g.append(H[i]-H[j]); lg.append(-12); ug.append(12)
    lo=np.r_[np.zeros(n),[LB[HI(i)] for i in range(8)],Q1[0],Q2[0]]; hi=np.r_[[HX[a,e] for a,e in use],[1e3]*8,Q1[1],TD]
    S=ca.nlpsol('S','ipopt',dict(x=ca.vertcat(q,H,s),f=f,g=ca.vertcat(*g)),{'print_time':0,'ipopt.print_level':0,'ipopt.sb':'yes','ipopt.tol':1e-10,'ipopt.constr_viol_tol':1e-10,'ipopt.bound_relax_factor':0.,'ipopt.max_iter':400}); R=S(x0=np.r_[q0,H0,s0],lbx=lo,ubx=hi,lbg=lg,ubg=ug); v=np.array(R['x']).ravel()
    X=np.zeros(P.n); X[114:116]=v[n+8:n+10]
    for i in range(8): X[HI(i)]=v[n+i]
    for k,(a,e) in enumerate(use): X[a]=v[k]; X[181+7*a+e]=1; X[573+a]=1; X[56+a]=r[a,e]
    for a,(i,j) in enumerate(ARC): X[122+a]=X[HI(i)]-X[HI(j)]-X[a]**2*X[56+a]
    X[179]=sum(c[a]@X[181+7*a:188+7*a] for a in range(56)); X[180]=.2*X[114]+.17*X[115]; X[178]=0.; v0=activity(P,56,X); X[178]=1.; X[178]=(P.cl[56]-v0)/(activity(P,56,X)-v0); return S.stats()['success'],objective(P,X),violation(P,X),X
def refine(use,s1,qr,rounds=25,lim=LIM):
    """refine until the design is above lim; qr is changed in place"""
    use=dict(use); out=[]
    for k in range(rounds):
        M=omodel(s1,qr=qr,lim=None,fix=tuple((a,int(a in use)) for a in range(56))); idx=M[0]; U=M[2]
        for a,e in use.items():
            for x,v,f in idx['X',a]:
                if f!=e: U[x]=0.; U[v]=0.
        h=highs(M,True,60,gap=1e-6); h.run(); i=h.getInfo(); st=h.modelStatusToString(h.getModelStatus())
        if i.primal_solution_status!=2: out.append(st); break
        x=np.array(h.getSolution().col_value); b=i.mip_dual_bound; out.append(round(b,4))
        if b>lim+.02: break
        n=0
        for a,e in use.items():
            q=sum(x[v] for _,v,_ in idx['X',a]); g=x[idx['g',a]]-r[a,e]*q*q; e_=max(-g,r[a,e]*q**3-x[idx['E',a]])
            if e_>1e-6: qr.setdefault(('t',a),[]).append(float(q)); n+=1
            if g>1e-5:
                br=qr.setdefault(a,[0.,2.]); k_=int(np.searchsorted(br,q)); lo,hi=br[max(0,k_-1)],br[min(k_,len(br)-1)]; wd=hi-lo
                if wd>1e-5: br.append(float(min(max(q,lo+.08*wd),hi-.08*wd))); br.sort(); n+=1
        if not n: out.append('no more cuts'); break
    return out
def job(t):
    s1,qr,lim,TL,seed=t; qr={a:list(b) for a,b in qr.items()}; t0=time.time(); log=[]; best=(1e9,None); low=0.; tried=set()
    while True:
        M=omodel(s1,qr=qr,lim=lim); idx=M[0]; h=highs(M,True,max(30,TL-(time.time()-t0)),gap=0.); h.setOptionValue('random_seed',seed); h.setOptionValue('mip_max_improving_sols',int(os.environ.get('SOLS','1'))); h.run(); st=h.modelStatusToString(h.getModelStatus()); i=h.getInfo(); n=sum(len(b)-2 for k,b in qr.items() if type(k)==int)
        if st=='Infeasible': return 'closed',s1,qr,lim,log,n,time.time()-t0,best,lim
        low=max(low,min(lim,i.mip_dual_bound if np.isfinite(i.mip_dual_bound) else 0)); have=i.primal_solution_status==2
        if have:
            x=np.array(h.getSolution().col_value); use=[];q0=[];W=[];G=[]
            for a in range(56):
                if x[idx['z',a]]<.5: continue
                X=idx['X',a]; k=max(X,key=lambda k:x[k[0]]); q=sum(x[v] for _,v,_ in X); use.append((a,k[2])); q0.append(max(q,1e-4)); W.append((x[idx['g',a]]-r[a,k[2]]*q*q,a,q)); e_=max(r[a,k[2]]*q*q-x[idx['g',a]],r[a,k[2]]*q**3-x[idx['E',a]]); tn=qr.setdefault(('t',a),[]); (tn.append(float(q)),G.append(e_)) if e_>1e-5 and min([abs(q-y) for y in tn]+[1.])>1e-5 else 0
            key=tuple(use); ex=None
            if key not in tried:
                tried.add(key)
                try: ok,o,vi,Y=exact(use,q0,[x[idx['H',k]] for k in range(8)],[x[idx['s1']],x[idx['s2']]]); ex=o if ok and vi<=1e-7 else None; best=(o,Y) if ok and vi<=1e-7 and o<best[0] else best
                except Exception: pass
            rf=refine(use,s1,qr,lim=lim); log.append((round(i.objective_function_value,2),None if ex is None else round(ex,3),n,round(time.time()-t0),rf[-1])); above=rf[-1]=='Infeasible' or (type(rf[-1])!=str and rf[-1]>lim)
            if above: G=[1.]; W=[]
            print('   %.5f..%.5f'%s1,log[-1],flush=True); W.sort(reverse=True); cut=0
            for g,a,q in W:
                if g<1e-4 or (cut>=4 and g<.1*W[0][0]): continue
                br=qr.setdefault(a,[0.,2.]); k=int(np.searchsorted(br,q)); lo,hi=br[max(0,k-1)],br[min(k,len(br)-1)]; wd=hi-lo
                if wd<1e-5: continue
                br.append(float(min(max(q,lo+.08*wd),hi-.08*wd))); br.sort(); cut+=1
            if not cut and not G: return 'stuck',s1,qr,lim,log,n,time.time()-t0,best,low
        if time.time()-t0>TL or not have: return 'time',s1,qr,lim,log,n,time.time()-t0,best,low
if __name__=='__main__':
    TT,NW,tag=float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; TL=float(os.environ.get('TL','900')); OUT='runs/w2/wfod_%s.pkl'%tag; seed=int(os.environ.get('SEED','0')); lim=LIM; best=UB0; t0=time.time(); nd=0
    if 'resume' in sys.argv: q=pickle.load(open(OUT,'rb')); T,done=q['T'],q['done']; assert q['lim']>=lim-1e-9
    else: b=[0.,1.,1.5,1.9,2.1,2.25,2.35,2.42,2.46,2.5]; T=[(0.,(u,v),{}) for u,v in zip(b[:-1],b[1:])][::-1]; done=[]
    print('limit %.6f'%lim,'open',[t[1] for t in T],'closed',[d[0] for d in done],flush=True); run=[]
    with mp.get_context('spawn').Pool(NW) as pool:
        while (T or run) and time.time()-t0<TT:
            while T and len(run)<NW: t=T.pop(0); run.append((t,pool.apply_async(job,((t[1],t[2],lim,TL,seed),))))
            for z in [z for z in run if z[1].ready()]:
                run.remove(z); how,s1,qr,li,log,n,dt,bst,low=z[1].get(); nd+=1
                if bst[0]<best-1e-6: best=bst[0]; np.save('runs/w2/wfod_best.npy',bst[1]); lim=min(lim,best*(1+FAC)); print('NEW BEST DESIGN %.9f viol %.1e'%(best,violation(P,bst[1])),flush=True)
                if how=='closed': done.append((s1,qr,li))
                else: m=(s1[0]+s1[1])/2; T+=[(low,(s1[0],m),qr),(low,(m,s1[1]),qr)]
                print('%.5f..%.5f'%s1,how,'rounds',len(log),'cuts',n,'%.0fs'%dt,'bound %.2f'%low,'relaxed/exact',[z[:2] for z in log[-6:]],'| open',len(T)+len(run),'share %.4f'%(sum(t[1][1]-t[1][0] for t in T+[z[0] for z in run])/2.5),'%.0fs'%(time.time()-t0),flush=True); pickle.dump(dict(T=T+[z[0] for z in run],done=done,lim=LIM,best=best),open(OUT,'wb'))
            time.sleep(.3)
    print('RESULT','ALL CLOSED' if not T and not run else 'open %d'%(len(T)+len(run)),'best %.9f'%best,'closed ranges',len(done),'%.0fs'%(time.time()-t0),flush=True)
