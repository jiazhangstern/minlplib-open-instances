"""Certified branch and bound: no solution of the relaxation (identical pools of 186 units, all arcs) with at most N pools has loss<=EPS.
   prove8.py EPS SECONDS WORKERS OUTDIR [N]      (append-only state in OUTDIR/nodes.jsonl; the same command continues a stopped run)
As prove4.py, but when all pools are named the choices are compared by how much of the remaining gap in the loss they close (budget just below the smallest loss the master allows), and the multipliers are also taken from a master that is hardly loosened (0.5 % and 0.1 %): nodes with a count of 17.02 can then be closed directly.  Same certificate and same file format as prove3.py.  Different is only the choice of the branching pair: the pairs are compared by solving all their children, shared among the workers;
first the pairs that were good at the parent, and all pairs when none of these leaves a single open child."""
from prove3 import *
import cert3,bbc
def tight(a,b): bbc.TOL,bbc.GAP=a,b          # accuracy of the column generation
MARG=.02; BASE=float(os.environ.get('BASE','40')); FLOWM=int(os.environ.get('FLOWM','6'))          # expected size of the tree below a node: about BASE^(N-v)
def flowcand(p,nd,act,d,n=12):
    """splits of named pools whose columns differ: whole deliveries (source -1), shares of a source (terminal -1), single flows; weighted with the prices"""
    P=np.full_like(p.hi,0.); o=p.kf>=0; P[o]=(d[:p.nM+1]@p.F)[p.kf[o]]; aP=np.minimum(np.abs(P),2.)*(p.hi>1e-6); m=len(nd.A); G_=[[],[],[]]
    for j in range(m):
        L=[(w,x/max(x.sum(),1e-12),y*x.sum()) for w,c,x,y in act if c==j]; W=sum(w for w,_,_ in L)
        if W<.5 or len(L)<2: continue
        w_=np.array([w for w,_,_ in L])/W; X=np.array([x for _,x,_ in L]); Y=np.array([y for _,_,y in L]); F=np.array([np.outer(x,y) for x,y in zip(X,Y)]); mf=np.tensordot(w_,F,1); T_=mf.sum(); q=mf.sum(1)/max(T_,1e-9); my=mf.sum(0); off=float((np.abs(mf-np.outer(q,my))*aP).sum())          # distance of the mean flows from one pattern
        dy=w_@np.abs(Y-my); dx=w_@np.abs(X-q)
        for t in np.argsort(-dy*(q@aP))[:3]:
            if dy[t]>.02 and .005<my[t]<p.cap-.01: G_[0].append((off+1e-3*float(dy[t]*(q@aP)[t]),(j,-1,int(t),round(float(my[t]),3))))
        for i in np.argsort(-dx*(aP@my))[:3]:
            if dx[i]>.0005 and 1e-4<q[i]<1-1e-4: G_[1].append((off+1e-3*float(dx[i]*(aP@my)[i]),(j,int(i),-1,round(float(q[i]),5))))
        dv=np.tensordot(w_,np.abs(F-mf),1); S=dv*np.abs(P)*(p.hi>1e-6)
        for k in np.argsort(-S,axis=None)[:4]:
            i,t=np.unravel_index(k,S.shape)
            if S[i,t]>1e-6 and dv[i,t]>.02: G_[2].append((float(S[i,t]),(j,int(i),int(t),round(float(mf[i,t]),3))))
    out=[]
    for g,k in zip(G_,(8,8,6)): out+=[(s_,f,0.) for s_,f in sorted(g,reverse=True)[:k]]
    return out
def fchild(nd,f): j,i,t,b=f; return [('<=',Node(nd.A,nd.split,nd.fl+((j,i,t,0,b),))),('>=',Node(nd.A,nd.split,nd.fl+((j,i,t,1,b),)))]
def kids(p,nd,q): return children(p,nd,tuple(q)) if len(q)==2 else fchild(nd,tuple(q))
def isfine(m,v,N): return m>=N-1 and v<N+.2          # all pools named: the count hardly moves any more, so choices are compared with 60 % of the loss budget and limits on single flows are tried too
def test(id_,r,cols,tls,hint):          # certificate; if the node stays open: its solution and the candidates
    p=G['p']; nd=dec(r); t0=time.time(); seed=G['seed']+id_; m=len(nd.A); out={'id':id_,'node':r}
    if m>p.N: return dict(out,status='closed',why='more than N designated pools')
    rD=p.nM+1+len(p.need)+len(p.Tl); act=None; vb=0.; tried=[]; found=[]; pool_=G['pool']+cols
    L=[(.1,1.),(.05,.4),(.2,1.),(.02,.1)] if hint>18.3 else [(.05,.4),(.02,.1),(.005,.02)] if hint>17.3 else [(.02,.1),(.005,.02),(.001,.005)] if hint>17.12 else [(.005,.02),(.0003,.001)] if hint>17.03 else [(.0003,.001)] if hint>17.003 else [(.0001,.0003),(0.,0.)]
    if hint<p.N+.0005 or str(id_) in os.environ.get('SPLITIDS','').split(','): L=[]          # hardly any room (or asked for with SPLITIDS=id,id,...): split, do not try to close
    for k,pe in enumerate(L):
        ok=False; tight(*((.00004,.0004) if pe[0]<.0002 else (.0002,.002) if pe[0]<.001 else (.0005,.005) if pe[0]<.003 else (.003,.03)))
        for z in range(16):
            v,ac,inf=solve(p,nd,pool_,tl=40.,seed=seed+k*31+z,pert=pe); d=inf.get('dual')
            if d is None: break
            if act is None: act=ac
            pool_=G['pool']+cols+[(x,y) for w,c,x,y in ac]; nocol=not all(inf.get('have',[True])); d2,D0=safe(p,nd,d); tv=D0+d2[rD:rD+m].sum()+0.
            if not nocol and tv<p.N+(.0004 if pe[0]<.0002 else .0008 if pe[0]<.001 else .004 if pe[0]<.003 else .012 if pe[0]<.01 else .03 if pe[0]<.03 else .07): vb=max(vb,tv) if z==0 else vb; tried.append((pe,round(float(tv),3),None)); break
            cert3.COLS=not nocol          # if a named pool cannot be filled at all, single pools found by the box search are no use to the master
            ok,i_=certify(p,nd,d,tl=60. if pe[0]<.0002 else tls[0],tl2=500. if pe[0]<.0002 else tls[1] if vb<17.6 else 90.); new=i_.pop('newcol',None); tried.append((pe,round(float(tv),3),round(float(i_.get('lb',0)),2),round(i_.get('t',0),1))+((len(new),) if new else ())); out['cert']={k_:(float(x) if isinstance(x,(float,np.floating)) else x) for k_,x in i_.items() if k_ in ('lb','why','t')}
            if new: pool_=pool_+new; found=found+new; continue
            vb=max(vb,tv); break
        out['tried']=tried; out['v']=float(max(vb,out.get('v',0.)))
        if d is None: continue
        if ok: return dict(out,status='closed',dual=[float(x) for x in d],t=time.time()-t0)
    tight(.003,.03)
    if act is None: v,act,inf=solve(p,nd,pool_,tl=60.,seed=seed+999); out['v']=float(v)
    cand=[(int(q[0]),int(q[1])) for q in scores(p,nd,act)]
    flows=[]
    if isfine(m,out['v'],p.N) or m>=FLOWM:
        fi=isfine(m,out['v'],p.N); b0=p.eps; tight(*((.0006,.006) if fi else (.003,.03)))
        for lev in ((.03,.07,.12,.2,.3,.42,.6,.8,.95) if fi else (0.,)):          # cut the loss budget until the count reacts
            v_,a_,i_=solve(p,nd,G['pool']+cols+found+[(x,y) for w,c,x,y in act],tl=30.,seed=seed+998,pert=(0.,-lev)); found=found+[(x,y) for w,c,x,y in a_][:40] if fi else found
            if v_>p.N+.004: break
            b0=p.eps*(1-lev)
        if fi:          # count as a function of the budget is convex: its slope (the multiplier of the loss row) gives the smallest loss L possible with N pools
            lo_,hi_=p.eps*(1-lev),b0; pk_=(lev,v_,a_,i_)
            for _ in range(3):          # closer to the critical budget
                if hi_-lo_<.03 or v_<=p.N+.004: break
                md=.5*(lo_+hi_); v2_,a2,i2=solve(p,nd,G['pool']+cols+found[-400:]+[(x,y) for w,c,x,y in act],tl=30.,seed=seed+997,pert=(0.,md/p.eps-1.)); found=found+[(x,y) for w,c,x,y in a2][:40]
                if v2_>p.N+.004: lo_=md; pk_=(1-md/p.eps,v2_,a2,i2)
                else: hi_=md
            lev,v_,a_,i_=pk_; b0=hi_
            be=max(-float(i_['dual'][p.nM]),1e-4) if i_.get('dual') is not None else .1; L_=min(b0,p.eps*(1-lev)+max(v_-p.N,0.)/be); out['lev']=(lev,float(v_),1./(be*(p.eps-L_+.05))); out['minloss']=round(L_,4)
        else: out['lev']=0.
        if i_.get('dual') is not None: flows=[f for _,f,_ in flowcand(p,nd,a_,i_['dual'])]; found=found+[(x,y) for w,c,x,y in a_]
    return dict(out,status='open' if cand or flows else 'stuck',cand=cand,flows=flows,extra=cols+found+[(x,y) for w,c,x,y in act],t=time.time()-t0)
def kids_of(r,q,extra,fine,best,seed):          # values of all children of pair q; stops as soon as the pair is worse than the best one
    p=G['p']; nd=dec(r); pool=G['pool']+extra; R=[]; key=0.; t0=time.time(); ch_=sorted(kids(p,nd,q),key=lambda u:u[0] not in ('new','split')); tight(*((.0006,.006) if fine else (.003,.03)))
    for name,ch in ch_:
        v1,a1,i1=solve(p,ch,pool[-500:],tl=15.,seed=seed,**({'pert':(0.,-fine[0])} if fine else {})); v1=30. if not all(i1.get('have',[True])) else min(v1,30.); R.append((v1,enc(ch),[(x,y) for w,c,x,y in a1])); key+=BASE**(p.N-v1) if not fine else float(np.exp(-5*min(max((v1-fine[1])*fine[2],-.2),1.2)))
        if key>best: return tuple(q),1e9,None,time.time()-t0
    return tuple(q),key,R,time.time()-t0
def final(r,q,extra,seed):
    p=G['p']; nd=dec(r); pool=G['pool']+extra; R=[]; t0=time.time(); tight(.0004,.004)
    for name,ch in kids(p,nd,q): v1,a1,i1=solve(p,ch,pool[-700:],tl=15.,seed=seed); R.append((30. if not all(i1.get('have',[True])) else min(v1,30.),enc(ch),[(x,y) for w,c,x,y in a1]))
    return tuple(q),0.,R,time.time()-t0
if __name__=='__main__':
    eps,TL,nw,out=float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; N=int(sys.argv[5]) if len(sys.argv)>5 else 17; seed=int(os.environ.get('SEED','0'))*100000; os.makedirs(out,exist_ok=True); f=out+'/nodes.jsonl'; t0=time.time(); tls=(15.,240.); todo={0:(0.,json.loads(os.environ.get('ROOT','[[],[]]')),[],[])}; nxt=1; cnt={}
    if os.path.exists(f):
        for L in open(f):
            try: r=json.loads(L)
            except Exception: continue
            todo.pop(r['id'],None); cnt[r['status']]=cnt.get(r['status'],0)+1
            for k,(v1,e) in zip(r['kid_ids'],r['kids']): todo[k]=(v1,e,[],[tuple(q) for q in r.get('rank',[])]); nxt=max(nxt,k+1)
        print('continues with',len(todo),'open nodes',cnt,flush=True)
    dep=lambda e:len(e[0])+len(e[1])+.1*len(e[2] if len(e)>2 else ())+.01*sum(map(len,e[0]))
    with mp.Pool(nw,initializer=init,initargs=(eps,N,seed)) as po, open(f,'a') as F:
        run=[]; B={}          # run: (kind, node, result);  B: nodes whose pairs are being compared
        def record(r,kids,rank=()):
            global nxt
            for k_ in ('cand','extra','flows'): r.pop(k_,None)
            r['kid_ids']=list(range(nxt,nxt+len(kids))); r['kids']=[(v2,e2) for v2,e2,_ in kids]; r['rank']=list(rank); F.write(json.dumps(r)+'\n'); F.flush(); cnt[r['status']]=cnt.get(r['status'],0)+1
            for i_,(v2,e2,c2) in zip(r['kid_ids'],kids): todo[i_]=(v2,e2,c2,list(rank))
            nxt+=len(kids); c_=r.get('cert',{}); print('%d'%r['id'],'m%d s%d'%(len(r['node'][0]),len(r['node'][1])),'v %.4f'%r.get('v',0),*(['L %.3f'%r['minloss'],'key %.2f'%r.get('key',9.)] if 'minloss' in r else []),r['status'],('s%d>t%d'%tuple(r['pair'])+' kids '+' '.join('%.2f'%x[0] for x in kids)+' pairs %d'%r['npairs']) if 'pair' in r else '',('pool %d s%d>t%d at %.2f'%tuple(r['flow'])+' kids '+' '.join('%.2f'%x[0] for x in kids)+' choices %d'%r['npairs']) if 'flow' in r else '',('lb %.3f'%c_['lb'] if 'lb' in c_ else c_.get('why','')) if c_ else '','try %d'%len(r.get('tried',[])),'%.0fs'%r.get('t',0),'| open',len(todo)+len(B)+sum(a[0]=='test' for a in run),cnt,'%.0fs'%(time.time()-t0),flush=True)
        def issue():
            """next piece of work, deepest node first"""
            c=[(dep(todo[k][1]),0,k) for k in todo]+[(dep(b['r']['node'])+.5,1,k) for k,b in B.items() if b['q'] or (b['go'] and not b['wait'])]
            if not c: return False
            _,kind,k=max(c)
            if kind==0: v1,e,cl,rk=todo.pop(k); run.append(('test',k,po.apply_async(test,(k,e,cl,tls,v1)),(v1,e,cl,rk))); return True
            b=B[k]
            if b['q']: q=b['q'].pop(0); b['wait']+=1; run.append(('pair',k,po.apply_async(kids_of,(b['r']['node'],q,b['r']['extra'],b['fine'],b['best'],seed+k)),q)); return True
            b['go']=False; b['wait']+=1; run.append(('final',k,po.apply_async(final,(b['r']['node'],b['pick'][0],b['r']['extra']+[u for r_ in b['pick'][2] for u in r_[2]],seed+k)),None)); return True
        def decide(k):          # all pairs issued so far have come back
            b=B[k]; r=b['r']; pick=b['pick']; lim=N+(MARG if not b['fine'] else .12)
            if b['rest'] and (pick is None or not b['fine'] and not r.get('flows') and sum(u[0]<lim for u in pick[2])>1): b['q'],b['rest']=b['rest'],[]; return
            if pick is None: r['status']='stuck'; record(r,[]); B.pop(k); return
            if b['fine'] and not b['done']: b['go']=True; b['done']=True; return
            r['key']=float(pick[1]) if b['fine'] else 0.
            q=pick[0]; R=sorted(pick[2],key=lambda u:u[0]); m=len(r['node'][0]); no=[]
            for j in range(m if len(q)==2 else 0):
                A=[sorted(map(tuple,a)) for a in r['node'][0]]; A[j]=sorted(set(A[j])|{q})
                if not any(sorted(map(tuple,a))==A[j] for _,e,_ in R for a in e[0]): no.append(j)
            r.update(status='branched',nofit=no,npairs=b['n'],t=r['t']+b['cpu'],**({'pair':[int(q[0]),int(q[1])]} if len(q)==2 else {'flow':list(q)})); rank=[q_ for _,q_ in sorted(b['keys']) if len(q_)==2][:16]; B.pop(k); record(r,R,rank)
        while (todo or run or B) and time.time()-t0<TL:
            while len(run)<nw and issue(): pass
            time.sleep(.02)
            for a in [a for a in run if a[2].ready()]:
                run.remove(a); kind,k,res,info=a
                try: r=res.get()
                except Exception as ex:
                    print(kind,'node',k,'failed',repr(ex),flush=True); time.sleep(1)
                    if kind=='test': todo[k]=info
                    else: B[k]['wait']-=1
                    if kind=='final': B[k]['go']=True
                    r=None
                if r is None: pass
                elif kind=='test':
                    if r['status']!='open': record(r,[]); continue
                    rk=[q for q in info[3] if q in set(r['cand'])]; fine=isfine(len(r['node'][0]),r['v'],N); first=rk+[q for q in r['cand'][:6] if q not in rk] if rk else r['cand']; first=r['flows']+(rk[:6]+[q for q in r['cand'][:3] if q not in rk[:6]]) if fine else (r['flows']+(rk[:8]+[q for q in r['cand'][:3] if q not in rk[:8]] if rk else r['cand']) if r['flows'] else first); B[k]={'r':r,'q':first,'rest':[q for q in r['cand'] if q not in first],'best':1e9,'pick':None,'keys':[],'fine':r.pop('lev',.4) if fine else 0,'wait':0,'go':False,'done':False,'n':0,'cpu':0.}; continue
                else:
                    b=B[k]; b['wait']-=1; b['cpu']+=r[3]
                    if kind=='final': b['pick']=(b['pick'][0],b['pick'][1],r[2])
                    else:
                        b['n']+=1
                        if r[2] is not None: b['keys'].append((r[1],r[0]))
                        if r[2] is not None and r[1]<b['best']: b['best']=r[1]; b['pick']=(r[0],r[1],r[2])
                if k in B and not B[k]['q'] and not B[k]['wait'] and not B[k]['go']: decide(k)
        print('END open',len(todo)+len(run)+len(B),cnt,'%.0fs'%(time.time()-t0),flush=True)
        if not todo and not run and not B and not cnt.get('stuck'): print('ALL NODES CLOSED: no solution with at most',N,'pools and loss <=',G['p'].eps if 'p' in G else float(os.environ.get('BUDGET',eps)),flush=True)
