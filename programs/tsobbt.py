"""tsobbt.py name rounds workers [soc|sdp] : range tightening for transmission switching (or plain) models against a target, every range taken from checked multipliers.
state: W ranges per bus, angle ranges per line, fixed switches.  Closed when the checked bound reaches UB*(1-1e-4)."""
import sys,json,copy,time,math; from elas import *; import elsw; from elaschk import ang_ok,thmap; from concurrent.futures import ProcessPoolExecutor
G={}
if __import__('os').environ.get('FINE'):          # better conditioned solver settings (bounds are recomputed by check2 either way)
    from relax3 import relax3
    relax2=lambda k,lo,hi,**q: relax3(k,lo,hi,OPT=dict(equilibrate_enable=False,static_regularization_constant=1e-7),**q)
def setup(nm,mode):
    P=read(nm); K=index(P,canon2(P)); A=ang_ok(P,K); K.th={}; tm=thmap(P,K) if A else {}
    for (a,b) in K.W:
        if not A: break
        i,j=tm[a],tm[b]
        if tuple(sorted((i,j))) in A: l,h=A[tuple(sorted((i,j)))]; K.th[a,b]=[l,h] if i>j else [-h,-l]
    assert all(abs(l+h)<1e-9 for l,h in K.th.values()); K.WL=dict(K.W); (sdp(K) if mode=='sdp' else soc(K))
    r=json.load(open('results/%s.json'%nm)); G.update(P=P,K=K,UB=float(r['best_primal']),nm=nm); G['T']=G['UB']*(1-1e-4+float(__import__('os').environ.get('SHIFT','0')))
def state0():
    K=G['K']; return dict(lo={b:K.lo[w] for b,w in K.bus.items()},hi={b:K.hi[w] for b,w in K.bus.items()},th={ab:list(t) for ab,t in K.th.items()},z={})
def model(S,fx=(),cutoff=False):
    K=G['K']; k=copy.copy(K); k.lo=list(K.lo); k.hi=list(K.hi); k.L=list(K.L); k.cones=list(K.cones); k.psd=list(K.psd); k.th=S['th']; k.volt=set(K.volt)
    for b,w in K.bus.items(): k.lo[w]=max(k.lo[w],S['lo'][b]); k.hi[w]=min(k.hi[w],S['hi'][b])
    for z,v in [*S['z'].items(),*fx]: k.lo[z]=k.hi[z]=float(v)
    k.W={ab:rq for ab,rq in K.W.items() if ab in k.th}; cuts(k,k.lo,k.hi); sw=k.sw; k.sw={z:s for z,s in sw.items() if s[0] in k.th}; elsw.swcuts(k,k.lo,k.hi); k.sw=sw; k.W=K.W
    for z,((a,b),on,off) in sw.items():
        for i,bus in ((0,a),(1,b)):
            l,h=k.lo[K.bus[bus]],k.hi[K.bus[bus]]
            k.L+=[({on[i]:1.,z:-h},-INF,1e-10),({on[i]:1.,z:-l},-1e-10,INF),({off[i]:1.,z:h},-INF,h+1e-10),({off[i]:1.,z:l},l-1e-10,INF)]
    if cutoff:
        u=k.n; k.n+=1; k.lo.append(1.); k.hi.append(1.); row={}; c0=0.
        for t,c in K.obj.items():
            if t==(): c0=c
            elif len(t)==1: row[t[0]]=row.get(t[0],0.)+c
            else: v=t[0]; assert t[0]==t[1] and c>0; s=k.n; k.n+=1; m=max(K.lo[v]**2,K.hi[v]**2)*(1+1e-9); k.lo.append(0.); k.hi.append(m); k.cones.append(([v],s,u)); row[s]=c
        k.L.append((row,-INF,G['T']*(1+1e-9)-c0))
    return k
def solve(k,obj=None):
    if obj is not None: k.obj=obj
    lo,hi=tighten(k); bad=lo>hi
    if (lo>hi+1e-7*(1+abs(hi))).any(): return 'propagation',INF,None
    m=(lo+hi)/2; lo[bad]=m[bad]-1e-8; hi[bad]=m[bad]+1e-8
    st,val,y,lam,Zs,xs=relax2(k,lo,hi,tl=120); lb=check2(k,lo,hi,y,lam,Zs)
    if 'nfeasible' in st: lb=INF if check2(k,lo,hi,y,lam,Zs,feas=True)>0 else -INF
    return st,(lb if lb==lb else -INF),xs
def job(a):
    kind,i,s,S=a; K=G['K']
    if kind=='V': st,lb,xs=solve(model(S,cutoff=True),{(K.bus[i],):float(s)}); return kind,i,s,lb
    if kind=='Z': st,lb,xs=solve(model(S,fx=((i,s),))); return kind,i,s,lb
    if kind=='R':                                  # least cosine product, largest/smallest sine product of line i
        r,q=K.W[i]; st,lb,xs=solve(model(S,cutoff=True),{(r,):1.} if s==0 else {(q,):-float(s)}); return kind,i,s,lb
    if kind=='A':                                  # s=+1: upper end of the angle of line i, s=-1: lower end
        r,q=K.W[i]; ab=i; tau=0.; best=None; la=math.sqrt(max(S['lo'][ab[0]],0)*max(S['lo'][ab[1]],0)); ua=math.sqrt(S['hi'][ab[0]]*S['hi'][ab[1]])
        for rep in range(2):
            st,lb,xs=solve(model(S,cutoff=True),{(q,):-s*math.cos(tau),(r,):s*math.sin(tau)})
            if lb==INF: return kind,i,s,-INF
            if s*S['th'][i][0 if s<0 else 1]-s*tau>=math.pi/2: tau=0.; continue
            v=-lb                                  # s*VaVb*sin(theta-tau) <= v
            if v<INF: x=v/la if v>=0 else v/ua; t=s*tau+(math.asin(x) if abs(x)<1 else 9.); best=t if best is None else min(best,t)
            if xs is None or not np.isfinite(xs[[r,q]]).all(): break
            tau=math.atan2(xs[q],xs[r])
        return kind,i,s,(best+1e-9 if best is not None else 9.)          # s*theta <= value
def root(S): st,lb,xs=solve(model(S)); return st,lb,xs
if __name__=='__main__':
    nm,R,NW=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); mode=sys.argv[4] if len(sys.argv)>4 else 'sdp'; setup(nm,mode); K=G['K']; S=state0(); t0=time.time(); st,lb,xs=root(S); print(nm,mode,'target %.4f UB %.4f'%(G['T'],G['UB']),'root',st,'%.4f'%lb,'%.1fs'%(time.time()-t0),flush=True); done=False
    X=np.array(min([solx(G['P'],z) for z in readsol(nm).values()],key=lambda x:objective(G['P'],x)),float)
    with ProcessPoolExecutor(NW,initializer=setup,initargs=(nm,mode)) as ex:
        if not S['th']:                                # no angle limits in the model: derive them
            L=list(K.WL); res={}
            for kind,i,s,v in ex.map(job,[('R',ab,s,S) for ab in L for s in (0,1,-1)],chunksize=4): res[i,s]=v
            for ab in L:
                if res[ab,0]==INF: raise SystemExit('infeasible')
                if res[ab,0]>1e-6: la=math.sqrt(S['lo'][ab[0]]*S['lo'][ab[1]]); f=lambda v:math.asin(min(max(v,0)/la,1.)) ; S['th'][ab]=[max(-f(-res[ab,-1])-1e-9,-1.5),min(f(-res[ab,1])+1e-9,1.5)]; assert (S['th'][ab][0]>-1.5+1e-12 and S['th'][ab][1]<1.5-1e-12) or res[ab,0]>(S['hi'][ab[0]]*S['hi'][ab[1]])**.5*math.cos(1.5)
            st,lb,xs=root(S); w=[t[1]-t[0] for t in S['th'].values()]; print('angles derived for',len(S['th']),'of',len(L),'lines, mean width %.1f max %.1f deg'%(np.degrees(np.mean(w)),np.degrees(max(w))),'root',st,'%.4f'%lb,'%.0fs'%(time.time()-t0),flush=True)
        for rd in range(R):
            zs=[z for z in K.sw if z not in S['z']]; J=[('V',b,s,S) for b in K.bus for s in (1,-1)]+[('A',ab,s,S) for ab in K.th for s in (1,-1)]+[('Z',z,v,S) for z in zs for v in (0,1)]; N=dict(lo=dict(S['lo']),hi=dict(S['hi']),th={a:list(t) for a,t in S['th'].items()},z=dict(S['z'])); inf=0; zb=[]
            for kind,i,s,v in ex.map(job,J,chunksize=4):
                if kind=='V':
                    if v==INF: inf+=1
                    elif s==1: N['lo'][i]=max(N['lo'][i],v-1e-9)
                    else: N['hi'][i]=min(N['hi'][i],-v+1e-9)
                elif kind=='A':
                    if v==-INF: inf+=1
                    elif s==1: N['th'][i][1]=min(N['th'][i][1],v)
                    else: N['th'][i][0]=max(N['th'][i][0],-v)
                else:
                    zb.append((v,i,s))
                    if v>=G['T']:
                        if i in N['z']: inf+=1
                        N['z'][i]=1-s
            S=N; json.dump(dict(lo=[*S['lo'].items()],hi=[*S['hi'].items()],th=[[a,t] for a,t in S['th'].items()],z=[*S['z'].items()]),open('runs/tsobbt_%s.json'%nm,'w'))
            st,lb,xs=root(S); w=[math.sqrt(S['hi'][b])-math.sqrt(S['lo'][b]) for b in K.bus]; a=[t[1]-t[0] for t in S['th'].values()]; print('round',rd,'V width mean %.4f'%np.mean(w),'angle width mean %.2f deg'%np.degrees(np.mean(a)),'fixed',len(S['z']),'off',[i for i,v in S['z'].items() if v==0],'infeasible flags',inf,'root',st,'%.4f gap to target %.4f'%(lb,G['T']-lb),'best single switch bounds',[(round(v,1),i,s) for v,i,s in sorted(zb,reverse=True)[:4]],'%.0fs'%(time.time()-t0),flush=True)
            if inf or lb>=G['T']: print('RESULT target reached'); break
