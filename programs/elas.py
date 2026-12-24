"""elas.py name : lower bound on the total balance violation (elastic cone relaxation + reverse-cone cuts from angle and voltage ranges); positive => infeasible"""
from pock import *
def build(nm,cap=5.):
    P=read(nm); K=index(P,canon2(P)); soc(K); K.obj={}; K.L=[(dict(l),a,z) for l,a,z in K.L]
    for i in K.bal:
        for s in (1.,-1.): v=K.n; K.n+=1; K.lo.append(0.); K.hi.append(cap); K.L[i][0][v]=s; K.obj[(v,)]=1.
    K.th={ab:[-.26,.26] for ab in K.W}
    return P,K
def cuts(k,lo,hi):
    """for v_a in [la,ua], v_b in [lb,ub], theta_b-theta_a in [t0,t1]: (wr cos f + wq sin f) >= cos d * v_a v_b >= cos d * (lower McCormick-type bound through w)"""
    for (a,b),(r,q) in k.W.items():
        t0,t1=k.th[a,b]; f=(t0+t1)/2; d=(t1-t0)/2*(1+1e-9)+1e-12; wa,wb=k.bus[a],k.bus[b]; la,ua,lb,ub=(math.sqrt(max(lo[wa],0)),math.sqrt(hi[wa]),math.sqrt(max(lo[wb],0)),math.sqrt(hi[wb])); c=math.cos(d); sa,sb=la+ua,lb+ub
        # v>= (w+l u)/(l+u) on [l,u]; v_a v_b >= la' v_b+ub.. two McCormick underestimators
        for (xa,xb) in ((la,lb),(ua,ub)):                 # v_a v_b >= xa v_b + xb v_a - xa xb
            k.L.append(({r:math.cos(f),q:math.sin(f),wb:-c*xa/sb,wa:-c*xb/sa},c*(xa*lb*ub/sb+xb*la*ua/sa-xa*xb)-1e-10,INF))
        k.L.append(({q:1.,r:-math.tan(t1)*(1+(1e-12 if t1>0 else -1e-12))},-INF,1e-12)); k.L.append(({q:1.,r:-math.tan(t0)*(1+(1e-12 if t0<0 else -1e-12))},-1e-12,INF))
def solve(K,th={},vb={},lnc=True,tl=600):
    k=copy.copy(K); k.lo=list(K.lo); k.hi=list(K.hi); k.L=list(K.L); k.th=dict(K.th); k.th.update(th)
    for b,(l,h) in vb.items(): w=k.bus[b]; k.lo[w]=max(k.lo[w],l*l*(1-1e-13)); k.hi[w]=min(k.hi[w],h*h*(1+1e-13))
    if lnc: cuts(k,k.lo,k.hi)
    lo,hi=tighten(k); st,val,y,lam,Zs,xs=relax2(k,lo,hi,tl=tl); return st,val,check2(k,lo,hi,y,lam,Zs),xs,k
if __name__=='__main__':
    nm=sys.argv[1]; P,K=build(nm)
    for l in (False,True):
        t=time.time(); st,val,lb,xs,k=solve(K,lnc=l); print(nm,'reverse-cone cuts',l,st,'min violation %.6f checked %.6f'%(val,lb),'%.0fs'%(time.time()-t),flush=True)
        g=sorted(((float(xs[K.bus[a]]*xs[K.bus[b]]-xs[r]**2-xs[q]**2),(a,b)) for (a,b),(r,q) in K.W.items()),reverse=True); print('  loosest lines',[(round(s,5),ab) for s,ab in g[:8]],'count >1e-4:',sum(s>1e-4 for s,_ in g))
