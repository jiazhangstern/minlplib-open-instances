"""fd.py: 'first delivery' cuts.  u(z,d,t)=1 if tank z has delivered to d in a period <= t.  Before the first delivery the tank has received G(source), sent R (other tanks) and D' (other customer);
 at the first delivery its amounts n_i satisfy sum n <= cap, limits v.n <= 0, n = initial lot + inflow components - outflow components.  This is a cone in (G,R,D',u): LP separation, dual = cut  sum alpha*flow >= beta*u.
 Rounded versions with switches (flow <= switch): sum ceil(alpha/s) switch >= ceil(beta/s) u."""
from gbm import *
TT=1+max(t for _,t in TP.values()); ST={(TP[z][0],TP[z][1]):z for z in nd}; arc=defaultdict(dict)
for f in SW: arc[NAME[f]][PER[f]]=f
CAP={z:max(float(P.ub[nd[ST[z,t]][3]]) for t in range(TT)) for z in range(NT)}; DD=[c for c in CN if c[0]=='D']
for f in SW: assert P.ub[f]<=1+1e-9
# components that can be in a tank at the start of period t (closure over the arcs)
can={(z,0):{ini[z][0]} for z in range(NT)}
for t in range(TT):
    for z in range(NT):
        s=set(can[z,t])
        for i in SUP:
            if t in arc.get('S%d>T%d'%(i,z),{}): s.add(i)
        for y in range(NT):
            if y!=z and t in arc.get('T%d>T%d'%(y,z),{}): s|=can[y,t]
        can[z,t+1]=s
VV={}
for f in dl:
    k=(dl[f],to[f]); v=[tuple(round(a*q[i,kq]-lim,12) for i in range(ns)) for _,kq,a,lim in LIM[SW[f]]]; v=sorted(set(v)); assert VV.setdefault(k,v)==v,'limits change with time'
class First:
    def __init__(s,z,d):
        s.z,s.d=z,d; m=Model(); cs=range(ns); a0,lot=ini[z]; s.src=['S%d'%i for i in SUP if 'S%d>T%d'%(i,z) in arc]+['T%d'%y for y in range(NT) if y!=z and 'T%d>T%d'%(y,z) in arc]
        s.oth=[e for e in DD if e!=d and (z,e) in VV]
        for i in cs: m.var(('n',i),0.,1e30); m.var(('r',i),0.,1e30)
        s.nb=len(s.src)+1+len(s.oth); s.k0=0
        # rows with changing right sides: G_src, R, D', cap*u, lot*u
        for y in s.src:
            cy=[int(y[1:])] if y[0]=='S' else sorted(can[int(y[1:]),TT-1])
            for i in cy: m.var(('g',y,i),0.,1e30)
            m.var(('sl',y),0.,1e30,-1.); d_={('g',y,i):1. for i in cy}; d_['sl',y]=-1.; m.row(-1e30,d_,0.)
        m.var(('sl','R'),0.,1e30,-1.); d_={('r',i):1. for i in cs}; d_['sl','R']=-1.; m.row(-1e30,d_,0.)
        for e in s.oth:
            for i in cs: m.var(('e',e,i),0.,1e30)
            m.var(('sl',e),0.,1e30,-1.); d_={('e',e,i):1. for i in cs}; d_['sl',e]=-1.; m.row(-1e30,d_,0.)
        # what a source tank y sends besides its own lot must have come in before: supplies by name, other lots with transfers
        s.up=[]
        for y in s.src:
            if y[0]=='S': continue
            yy=int(y[1:]); cy=[i for i in sorted(can[yy,TT-1]) if i!=ini[yy][0]]
            sp=[i for i in SUP if 'S%d>T%d'%(i,yy) in arc]
            m.var(('sl',y,'t'),0.,1e30,-1.); d_={('g',y,i):1. for i in cy if i not in sp}; d_['sl',y,'t']=-1.
            for i in sp:
                m.var(('sl',y,i),0.,1e30,-1.); m.var(('x',y,i),0.,1e30); d_['x',y,i]=1.; m.row(-1e30,{('g',y,i):1.,('x',y,i):-1.,('sl',y,i):-1.},0.); s.up.append((y,i))
            m.row(-1e30,d_,0.); s.up.append((y,'t'))
        s.nb+=len(s.up)
        m.row(-1e30,{('n',i):1. for i in cs},0.)
        for i in cs:
            d_={('n',i):1.,('r',i):1.}
            for y in s.src:
                if ('g',y,i) in m.ix: d_['g',y,i]=-1.
            for e in s.oth: d_['e',e,i]=1.
            m.row(0.,d_,0.)
        s.own=s.nb+1+a0; s.lot=lot
        for v in VV[z,d]: m.row(-1e30,{('n',i):v[i] for i in cs if abs(v[i])>1e-12},0.)
        for e in s.oth:
            for v in VV[z,e]: m.row(-1e30,{('e',e,i):v[i] for i in cs if abs(v[i])>1e-12},0.)
        s.m=m; m.solve(60,lp=True); s.h=m.h; s.h.setOptionValue('time_limit',1e9)
    def sep(s,x,u=1.):
        """x: amounts (sources, R, D'), u -> (distance, alpha, beta)"""
        nr=s.nb+2; id_=np.array(list(range(s.nb+1))+[s.own],dtype=np.int32); up=np.array(list(x)+[CAP[s.z]*u,s.lot*u],float); lo=up.copy(); lo[:-1]=-1e30; s.h.changeRowsBounds(nr,id_,lo,up); s.h.run()
        st=s.h.getModelStatus()
        if st!=highspy.HighsModelStatus.kOptimal: return None
        y=-np.array(s.h.getSolution().row_dual)[id_]; v=-s.h.getInfo().objective_function_value
        # v(x,u) = -(sum_k (-y_k)... ) : value of min slack is linear in the right sides with the duals
        al=-y[:s.nb]; be=float(y[s.nb]*CAP[s.z]+y[s.nb+1]*s.lot); return v,al,be
FD={k:First(*k) for k in VV}
def sums(z,d,t):
    """flows of each group in periods < t"""
    F=FD[z,d]; o=[[f for u,f in arc['%s>T%d'%(y,z)].items() if u<t] for y in F.src]; o.append([f for f in SW if fr[f]=='T%d'%z and to[f][0]=='T' and PER[f]<t])
    for e in F.oth: o.append([f for f in dl if dl[f]==z and to[f]==e and PER[f]<t])
    for y,i in F.up:
        o.append([f for f in SW if to[f]==y and PER[f]<t-1 and (fr[f][0]=='T' if i=='t' else fr[f]=='S%d'%i)])
    return o
GR={(z,d,t):sums(z,d,t) for z,d in VV for t in range(TT)}
def addu(m,E=None,integer=False):
    for z,d in VV:
        if E is not None and z not in E: continue
        for t in range(TT):
            m.var(('u',z,d,t),0.,1.,0.,int(integer)); f=arc['T%d>%s'%(z,d)].get(t)
            if f is not None: m.row(-1e30,{SW[f]:1.,('u',z,d,t):-1.},0.)
            if t: m.row(0.,{('u',z,d,t):1.,('u',z,d,t-1):-1.},1e30)
    return m
def coef(z,d,t,al,off=()):
    c=defaultdict(float)
    for a,fl in zip(al,GR[z,d,t]):
        if a>1e-9:
            for f in fl:
                if f not in off: c[f]+=float(a)
    return c
def mkcut(z,d,t,al,be,off=()):
    r={('u',z,d,t):-be}
    for a,fl in zip(al,GR[z,d,t]):
        if a>1e-9:
            for f in fl:
                if f not in off: r[f]=r.get(f,0.)+float(a)      # a flow can be in two groups (sent by the tank and received by a source tank): the coefficients add up
    return (0.-1e-7,r,1e30)
KEY={}
def rcut(z,d,t,al,be,s,off=()):
    r={('u',z,d,t):-float(math.ceil(be/s-1e-6))}
    for f,a in coef(z,d,t,al,off).items(): r[SW[f]]=float(math.ceil(a/s-1e-9))
    return (0.,r,1e30)
def rounded(z,d,t,al,be,off=()):
    out=[]
    for s in sorted({round(float(a),9) for a in al if a>1e-7}|{be/k for k in (1,2,3)}):
        if s<=1e-7: continue
        r={('u',z,d,t):-float(math.ceil(be/s-1e-6))}
        for f,a in coef(z,d,t,al,off).items(): r[SW[f]]=float(math.ceil(a/s-1e-9))
        out.append((0.,r,1e30)); KEY[id(out[-1])]=(z,d,tuple(float(a) for a in al),float(be),float(s))
    return out
def viol(c,x,ix): s=sum(v*x[ix[j]] for j,v in c[1].items()); n=max(abs(v) for v in c[1].values()); return (c[0]-s)/n
seen=set(); KEEP=[]
def separate(x,ix,off=(),tol=1e-4):
    new=[]
    for z,d in VV:
        if ('u',z,d,0) not in ix: continue
        for t in range(TT):
            u=x[ix['u',z,d,t]]
            if u<1e-6: continue
            v=[sum(x[ix[f]] for f in fl) for fl in GR[z,d,t]]
            for uu,vv in ((u,v),(1.,[a/u for a in v])):
                r=FD[z,d].sep(vv,uu)
                if r is None or r[2]<=1e-9: continue
                c0=mkcut(z,d,t,r[1],r[2],off); KEY[id(c0)]=(z,d,tuple(float(a) for a in r[1]),float(r[2]),None); KEEP.append(c0)
                for c in [c0]+rounded(z,d,t,r[1],r[2],off):
                    if viol(c,x,ix)>tol:
                        k=(z,d,t,tuple(sorted((str(a),round(b,6)) for a,b in c[1].items())))
                        if k not in seen: seen.add(k); new.append(c); KEEP.append(c)
    return new
def withu(X):
    for z,d in VV:
        a=0.
        for t in range(TT):
            f=arc['T%d>%s'%(z,d)].get(t)
            if f is not None and X[f]>1e-9: a=1.
            X['u',z,d,t]=a
    return X
if __name__=='__main__':
    for z,d in sorted(VV):
        F=FD[z,d]; r=F.sep([0.]*F.nb); need=r[0] if r else None; line='T%d>%s own lot %d (%.2f): least total movement %s'%(z,d,*ini[z],None if r is None else round(r[0],3))
        # least amount sent away
        c=np.zeros(len(F.m.ub)); 
        for y in F.src: c[F.m.ix['sl',y]]=-1e-6
        c[F.m.ix['sl','R']]=-1.
        for e in F.oth: c[F.m.ix['sl',e]]=-1.
        F.h.changeColsCost(len(c),np.arange(len(c),dtype=np.int32),c); F.h.run(); s=np.array(F.h.getSolution().col_value); print(line,'least sent %.3f'%(s[F.m.ix['sl','R']]+sum(s[F.m.ix['sl',e]] for e in F.oth)),'with',{y:round(float(s[F.m.ix['sl',y]]),3) for y in F.src if s[F.m.ix['sl',y]]>1e-6})
