"""python z/pc.py name seconds workers tag [resume] : certified proof by pieces. Env FAC (limit = listed*(1+FAC)), STALL (split when a full cycle removes less than this share), TLS/TLR LP times.
A piece is tightened by range LPs (r) and shaving (s) on the groups TC, F, y, always the step with the best recent rate; when all stall it is split near the listed point. Nodes: path -> dict(events, cut, split, closed). Replay: z/chkp.py."""
import signal; from shv import *; import shv
def shave2(a): r=shave(a); return (*r,shv.S_.vb)                 # also the bound of a part that could not be removed
STALL=float(os.environ.get('STALL','.06'))
def pini(nm): global R_; sini(nm); shv.S_=globals()['S_']=S0(nm); R_=Oc(nm,{}); signal.signal(signal.SIGINT,signal.SIG_IGN)
def S0(nm): s=Oc(nm,{}); s.ST=0; s.IT=(int(os.environ.get('ITS','4000')),1500); return s
def rtask(a):
    j,l,u,bas=a; s=R_; lo,hi=s.lo.copy(),s.hi.copy(); lo[s.bv]=l; hi[s.bv]=u; return j,l,u,s.rng(j,lo,hi,bas)
def score(a):
    j,m,l,u,bas=a; s=S_; v=[]
    for k in (0,1):
        lo,hi=s.lo.copy(),s.hi.copy(); lo[s.bv]=l; hi[s.bv]=u; (hi if k==0 else lo)[j]=m; o=s.solve(lo,hi,bas,tl=float(os.environ.get('TLS','4'))); v.append(INF if o[0]=='Infeasible' and o[4] is not None else o[1])
    return j,m,v
if __name__=='__main__':
    nm,TL,NW,tag=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; t0=time.time(); OUT='runs/w2/pc_%s%s.pkl'%(nm,tag); F=Oc(nm,{}); F.ST=0; F.NS=5; F.GT=1e-5; F.IT=(20000,6000); bv=F.bv; w00=F.hi-F.lo; nmv=F.names; G={'TC':[int(j) for j in bv if nmv[j][0] in 'TC'],'F':[int(j) for j in bv if nmv[j][0]=='F'],'y':[int(j) for j in bv if nmv[j][0]=='y']}; pos={int(j):i for i,j in enumerate(bv)}
    ZB='runs/w2/zboot_%s.pkl'%nm; b0=None
    if os.path.exists(ZB): q=pickle.load(open(ZB,'rb'))[1]; k=F.nr-1; b0=(q[0],np.r_[q[1][:k],np.int8(1),q[1][k:]])
    if 'resume' in sys.argv: q=pickle.load(open(OUT,'rb')); assert q['lim']==F.lim; nodes,todo=q['nodes'],q['todo']+([q['cur']] if q.get('cur') else [])                   # the piece in progress goes on from its saved steps
    else: nodes={}; todo=[('',F.lo[bv].copy(),F.hi[bv].copy(),b0,None,F.N.UB*0)]
    cur=None
    def save(): tmp=OUT+'.tmp'; pickle.dump(dict(name=nm,fac=FAC,lim=F.lim,lo0=F.lo[bv],hi0=F.hi[bv],bv=bv,nodes=nodes,todo=todo,cur=cur),open(tmp,'wb')); os.replace(tmp,OUT)
    ts=60
    print(nm,'limit %.8f'%F.lim,'listed %.8f'%F.N.UB,'pieces waiting',len(todo),flush=True)
    with mp.get_context('spawn').Pool(NW,pini,(nm,)) as pool:
        def stream(fn,items,take):
            it=iter(items); run=[]; more=True; stop=False
            while (more or run) and not stop:
                while more and len(run)<NW+2:
                    q=next(it,None)
                    if q is None: more=False; break
                    a=q()
                    if a is not None: run.append(pool.apply_async(fn,(a,)))
                for r_ in [r_ for r_ in run if r_.ready()]:
                    run.remove(r_)
                    if not stop and take(r_.get()): stop=True
                time.sleep(.002)
            for r_ in run: r_.wait()
        while todo and time.time()-t0<TL:
            path,l0,u0,bas,cut,vb,*pe=todo.pop(); lo,hi=F.lo.copy(),F.hi.copy(); lo[bv]=l0; hi[bv]=u0; ev=pe[0] if pe else []; done=False; fr={}; dr={}; tq=time.time(); rate={a+g:((9e9 if a+g in os.environ['FIRST'].split(',') else 0.) if 'FIRST' in os.environ else 9e9 if a in os.environ.get('STEPS','rs') else 0.) for a in 'rs' for g in G}; tp=time.time(); last=-INF; hist=[]
            def fs(j,sd):                                                       # share tested; a part that holds the listed point cannot be removed before the bound is close to the limit
                f=fr.get((j,sd),.5); w=hi[j]-lo[j]; d=((F.x0[j]-lo[j]) if sd>0 else (hi[j]-F.x0[j]))/max(w,1e-12)
                return min(f,.9*d) if F.lim-last>.1 and 0<=d<=1 else f
            def cur_():
                global cur,ts
                cur=(path,lo[bv].copy(),hi[bv].copy(),bas,cut,last,list(ev))
                if time.time()-t0>ts: ts=time.time()-t0+30; save()
            def rootlp():
                global bas_
                o=F.solve(lo,hi,bas,tl=8.) if bas is not None else None
                if o is None or (o[0]!='Infeasible' and (o[5] is None or o[0]!='Optimal' or F.stalled)):
                    v_,y_=F.ipmcost(lo,hi,tl=120.)
                    if y_ is not None: return 'Infeasible',v_,None,None,y_,None
                    o=ipmroot(F,lo,hi,tl=120.)
                return o
            while True:
                o=rootlp(); last=max(last,o[1]) if np.isfinite(o[1]) else last
                if o[0]=='Infeasible' and o[4] is not None and len(o[4])==len(F.rl)+4*F.p: i=np.nonzero(o[4])[0]; ev.append((lo[bv].copy(),hi[bv].copy(),('inf',-1,0,0.,i,o[4][i]))); done=True; break
                if o[5] is not None and o[0]=='Optimal': bas=o[5]
                width=lambda: float(np.mean((hi[bv]-lo[bv])/np.maximum(w00[bv],1e-12)))
                if time.time()-t0>TL: break
                st=max(rate,key=rate.get)
                if rate[st]<=0 or (len(hist)>=3 and max(hist[-6:])<STALL/2 and max(rate.values())<9e9): break
                g=st[1:]; t=time.time(); w0=(hi-lo).copy(); js=[j for j in G[g] if w0[j]>1e-4*w00[j] and w0[j]>1e-7]; js.sort(key=lambda j:-w0[j]/w00[j]); cnt=[0,0]
                if st[0]=='r':
                    def take(r):
                        j,l,u,rec=r; cnt[0]+=1
                        for e in rec:
                            if e[0]=='inf': ev.append((l,u,e)); return True
                            if e[2]>0 and e[3]>lo[j]: ev.append((l,u,e)); lo[j]=min(e[3],hi[j]); cnt[1]+=1
                            elif e[2]<0 and e[3]<hi[j]: ev.append((l,u,e)); hi[j]=max(e[3],lo[j]); cnt[1]+=1
                        return False
                    n0=len(ev); stream(rtask,[(lambda j=j:(j,lo[bv],hi[bv],bas)) for j in js],take); done=len(ev)>n0 and ev[-1][2][0]=='inf'
                else:
                    for q_ in [q_ for q_ in dr if last-dr[q_]>.15*(F.lim-dr[q_])]: fr[q_]=.5; dr.pop(q_)
                    T=[(j,sd) for j in js for sd in (1,-1) if fs(j,sd)>.04]; T.sort(key=lambda q:-fs(*q)*w0[q[0]]/w00[q[0]])
                    def take(r):
                        global done
                        global tq
                        j,sd,f,e,_,vq=r; cnt[0]+=1
                        if time.time()-tq>40: tq=time.time(); cur_(); print('     ',st,'done',cnt[0],'of',len(T),'removed',cnt[1],'width %.4f'%width(),'%.0fs'%(tq-t0),flush=True)
                        if e is None:
                            fr[j,sd]=f*.45
                            if np.isfinite(vq):                                                  # size of the next part from the bound reached (choice of test only)
                                up=(vq-last)/max(F.lim-last,1e-9)
                                if up<.03: fr[j,sd]=0.; dr[j,sd]=last
                                else: fr[j,sd]=max(.05,min(.8*f,f-(1-f)*(1/up-1)))
                            return False
                        cnt[1]+=1; fr[j,sd]=min(.7,f*1.4); m=e[2][3]
                        if (sd>0 and m>=hi[j]) or (sd<0 and m<=lo[j]): ev.append(e); ev.append((None,None,('emp',j,sd,m,np.zeros(0,np.int64),np.zeros(0)))); return True
                        if sd>0 and m>lo[j]: ev.append(e); lo[j]=m
                        elif sd<0 and m<hi[j]: ev.append(e); hi[j]=m
                        return False
                    n0=len(ev); stream(shave2,[(lambda q=q:(*q,fs(*q),lo[bv],hi[bv],bas) if hi[q[0]]-lo[q[0]]>1e-7 else None) for q in T],take); done=len(ev)>n0 and ev[-1][2][0]=='emp'
                if done: break
                cur_()
                gain=float(np.mean(1-(hi[bv]-lo[bv])[w0[bv]>1e-9]/w0[bv][w0[bv]>1e-9])); dt=time.time()-t; hist.append(gain); [rate.__setitem__(k,rate[k]*1.6) for k in rate if k!=st and gain>.01]; rate[st]=gain/dt if gain>.004 else 0.
                if gain>.03: [rate.__setitem__(k,1e-4) for k in rate if rate[k]==0. and k!=st and k[0] in os.environ.get('STEPS','rs') and ('ONLY' not in os.environ or k[1:] in os.environ['ONLY'].split(','))]
                print('  ',path or 'root',st,'bound %.4f'%last,'steps %d of %d'%(cnt[1],cnt[0]),'gain %.3f'%gain,'width %.4f'%width(),'%.0fs'%dt,'total %.0fs'%(time.time()-t0),flush=True)
            nodes[path]=dict(ev=ev,cut=cut,closed=done); cur=None
            if done: print(' piece',path or 'root','CLOSED','waiting',len(todo),'%.0fs'%(time.time()-t0),flush=True); save(); continue
            if time.time()-t0>TL: todo.append((path,lo[bv].copy(),hi[bv].copy(),bas,cut,last,ev)); nodes.pop(path); save(); print('time is up, piece saved'); break
            C=[]                                                         # split: near the listed point (or the middle when it is outside)
            for j in G['F']+G['TC']:
                w=hi[j]-lo[j]
                if w<.02*w00[j] or w<1e-6: continue
                x=F.x0[j]; ins=lo[j]<=x<=hi[j]; C.append((w/w00[j],j,float(((x+.15*w) if x-lo[j]<hi[j]-x else (x-.15*w)) if ins else (lo[j]+hi[j])/2)))
            C.sort(reverse=True); R=[]; stream(score,[(lambda c=c:(c[1],c[2],lo[bv],hi[bv],bas)) for c in C[:80]],lambda r:R.append(r) and False); cap=F.lim*(1+1e-4); val=lambda v:min(v,cap)-last if np.isfinite(v) or v>0 else 0.; j,m,v=max(R,key=lambda r:(max(val(r[2][0]),1e-6)*max(val(r[2][1]),1e-6)))
            nodes[path]['split']=(j,m); print(' piece',path or 'root','SPLIT on',nmv[j],'at %.4f'%m,'bounds of the sides %.4f %.4f'%tuple(v),'%.0fs'%(time.time()-t0),flush=True); ch=[]
            for k in (0,1): l,u=lo[bv].copy(),hi[bv].copy(); (u if k==0 else l)[pos[j]]=m; ch.append((path+str(k),l,u,bas,(j,-1 if k==0 else 1,m),v[k]))
            ch.sort(key=lambda c:c[5]); todo+=ch; save()                                                       # the side with the higher bound is done first
        pool.terminate()
    save(); print('PROVED: all pieces closed under the limit %.8f'%F.lim if not todo else 'RESULT open pieces %d'%len(todo),'pieces',len(nodes),'steps',sum(len(q['ev']) for q in nodes.values()),'%.0fs'%(time.time()-t0))
