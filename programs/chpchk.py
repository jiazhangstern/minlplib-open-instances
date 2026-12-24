"""chp_shorttermplan1b: (1) the cut formulas never remove a true point, (2) the listed point satisfies every kept row and every cut, (3) load limits come from real rows"""
import sys; sys.argv=['x','chp_shorttermplan1b','0','1']; import io,contextlib
src_=open('chp.py').read().split("h=highspy.Highs()")[0]; exec(src_); rng=np.random.default_rng(5); w=-1e9; wl=-1e9; n=0
for k,on,x,y,c,q,L_,U_ in rel:
    f=lambda s_:q[0]+q[1]*s_+q[2]*s_*s_; xs=rng.uniform(L_,U_,40); z=np.zeros(P.n)
    for s0 in rng.uniform(L_,U_,20):
        v,d=f(s0),q[1]+2*q[2]*s0
        if q[2]>0: d=(f(U_)-f(L_))/(U_-L_); v=f(L_); s0=L_
        # on=1: y at most f(x)/c -> cut c*y - d*x - (v-d*s0)*on <= 0
        w=max(w,((f(xs)-d*xs-(v-d*s0))/(1+abs(f(xs)))).max()); wl=max(wl,(c*X[y]-d*X[x]-(v-d*s0)*X[on])/(1+abs(v))); n+=40
    for s0 in xs[:5]:           # the polynomial really is the model row
        z[:]=0; z[on]=1; z[x]=s0; z[y]=f(s0)/c; assert abs(activity(P,k,z)-P.cu[k])<1e-6*(1+abs(f(s0)))
    assert P.cu[k]==0 and c>0 and on in I and P.lb[on]==0 and P.ub[on]==1
print('points tested',n,'largest violation of a cut by a true point %.1e'%w,'by the listed point %.1e'%wl,'| listed value',UB,'its violation %.1e'%violation(P,X),'| sense',P.sense,'rows dropped',len(other))
