"""Second check of a finished tree (nodes.jsonl): verify.py EPS OUTDIR WORKERS [N]
1. The tree is complete: root = empty node; the children of a branched node on pair q are 'no pool carries lo/2', 'with designated pool j' for every j, 'new pool'; a missing 'with j' must be excluded by w(i,t)*w(j,u)=w(i,u)*w(j,t) (exact fractions).
2. Every closed node is certified again from its STORED multipliers with the other implementation of the box bounds (cert_slow.py: numpy/scipy rows and weak duality, no capacity-slack rows, other LP seeds).  If the stored multipliers do not finish in the time limit, new multipliers are computed with other seeds."""
import json,multiprocessing as mp,random
from fractions import Fraction as Fr
from prove3 import *
import cert,cert_slow
from cert import certify          # the plain certificate loop, with the box bounds replaced below
def tree_ok(R,p):
    by={r['id']:r for r in R}; assert len(by)==len(R); norm=lambda e:(tuple(frozenset(map(tuple,A)) for A in e[0]),frozenset(map(tuple,e[1])),tuple(map(tuple,e[2])) if len(e)>2 else ()); assert by[0]['node']==[[],[]]; seen=set(); st=[0]; F=lambda x:Fr(float(x))
    while st:
        r=by[st.pop()]; assert r['id'] not in seen; seen.add(r['id'])
        if r['status']=='closed': assert not r['kids']; continue
        assert r['status']=='branched',r['status']; A=[frozenset(map(tuple,a)) for a in r['node'][0]]; sp_=frozenset(map(tuple,r['node'][1])); fl=norm(r['node'])[2]
        if 'flow' in r:          # one named pool: one flow, its whole delivery to t (i=-1) or the share of source i (t=-1) is at most b, or at least b
            j,i,t,b=r['flow']; assert 0<=j<len(A) and len(A[j]) and (0<=t<p.a.nT and 0<b<p.cap if i==-1 else 0<=i<p.a.nS and 0<b<1 if t==-1 else i>=0 and t>=0 and p.kf[i,t]>=0 and 0<b<p.hi[i,t]); got=[norm(e) for v,e in r['kids']]; assert len(got)==2 and set(got)=={(tuple(A),sp_,fl+((j,i,t,0,b),)),(tuple(A),sp_,fl+((j,i,t,1,b),))} and len(r['kid_ids'])==2
            for k,(v,e) in zip(r['kid_ids'],r['kids']): assert norm(by[k]['node'])==norm(e); st.append(k)
            continue
        q=tuple(r['pair']); assert q in p.need and q not in sp_ and not any(q in a for a in A); assert len(set(A))==len(A)
        want=[(tuple(A),sp_|{q},fl),(tuple(A+[frozenset({q})]),sp_,fl)]; des={x for a in A for x in a}|{q}
        def h(x,own):          # most that the pool carrying the pairs own can take of pair x
            v=F(p.hi[x]); v=v if x in own or x not in des else v/2
            return min(v,F(p.lo[x])/2) if x in sp_ else v
        for j,a in enumerate(A):
            b=a|{q}
            if j in r['nofit']: assert any(i!=k and t!=u and F(p.lo[i,t])/2*F(p.lo[k,u])/2>h((i,u),b)*h((k,t),b) for i,t in b for k,u in b),'excluded merge without reason'
            else: want.append((tuple(A[:j]+[b]+A[j+1:]),sp_,fl))
        got=[norm(e) for v,e in r['kids']]; assert len(got)==len(want) and set(got)==set(want); assert len(r['kid_ids'])==len(got)
        for k,(v,e) in zip(r['kid_ids'],r['kids']): assert norm(by[k]['node'])==norm(e); st.append(k)
    assert seen==set(by); return sum(r['status']=='closed' for r in R)
def leaf(r):
    p=G['p']; nd=dec(r['node']); cert.PB=cert_slow.PB; cert_slow.CAPR=int(os.environ.get('CAPR','0')); t0=time.time(); G['n']=G.get('n',0)+1
    if len(nd.A)>p.N: return r['id'],True,'more than N designated pools',0.
    def run(d,tl2):
        d2,D0=safe(p,nd,d); rD=p.nM+1+len(p.need)+len(p.Tl); s_=D0+d2[rD:rD+len(nd.A)].sum()-p.N; return certify(p,nd,d,tl=1e9,tl2=tl2,eps=min(.0011,.25*max(s_,.003)/p.N))
    ok,i_=run(np.array(r['dual']),float(os.environ.get('VTL','7200'))); how='stored multipliers'; k=0
    while not ok and k<6: v,act,inf=solve(p,nd,G['pool'],tl=40.,seed=G['seed']+r['id']*17+k,pert=((.05,.4),(.02,.1),(.1,1.))[k%3]); d=inf.get('dual'); k+=1; how='new multipliers %d'%k; ok,i_=run(d,600.) if d is not None else (False,{})
    return r['id'],ok,how,time.time()-t0
if __name__=='__main__':
    eps,out,nw=float(sys.argv[1]),sys.argv[2],int(sys.argv[3]); N=int(sys.argv[4]) if len(sys.argv)>4 else 17; R=[json.loads(l) for l in open(out+'/nodes.jsonl')]; p=Prob(eps,N); print('loss budget',p.eps,'ranges for',eps); print('tree complete:',len(R),'nodes,',tree_ok(R,p),'leaves',flush=True); L=[r for r in R if r['status']=='closed']; f=out+'/verified.jsonl'; done=set()
    if os.path.exists(f): done={json.loads(l)[0] for l in open(f) if json.loads(l)[1]}
    L=[r for r in L if r['id'] not in done]; L.sort(key=lambda r:(r.get('v') or 0.));          # tightest first
    t0=time.time(); bad=[]; n=len(done)
    with mp.Pool(nw,initializer=init,initargs=(eps,N,7000000)) as po, open(f,'a') as F:
        for x in po.imap_unordered(leaf,L):
            F.write(json.dumps(x)+'\n'); F.flush(); n+=1
            if not x[1]: bad.append(x[0]); print('NOT confirmed',x,flush=True)
            if n%20==0: print(n,'leaves confirmed, failed',len(bad),'%.0fs'%(time.time()-t0),flush=True)
    print('END confirmed',n-len(bad),'failed',bad,'%.0fs'%(time.time()-t0)); print('ALL LEAVES CONFIRMED' if not bad else 'NOT COMPLETE')
