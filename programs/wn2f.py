"""reduced form of waterno2_T: power functions of the three pumping stations. station 1: up to 3 equal pumps; 2: classes a,b with up to 2 each and a valve; 3: up to 2.
x = level difference worked against: a, b-a, c-b.  All pumps of a class share speed, head falls with flow at fixed speed, so running pumps of a class have equal flow."""
import numpy as np, math
CL=dict(A=dict(h=(57.2814121,-37.5407324,-27.42831624),p=(13.94696158,24.46510819,-7.28623839,-23.57687014),q=(.2,.8),s=(.6,1.),pm=54.1717996137183*.309838295393634),
        B=dict(h=(76.45219958,-43.14087708,-50.37356589),p=(29.29404529,-108.39408287,442.21990639,-454.58448169),q=(.25,.5),s=(.8,1.),pm=93.045051789432*.309838295393634),
        C=dict(h=(69.39622571,-58.31011875,25.39911174),p=(25.92674585,18.13482123,22.12766012,-42.68950769),q=(.4,.7),s=(.85,1.),pm=112.384987749469*.309838295393634),
        D=dict(h=(34.92732674,2.03724124,-63.61644904),p=(17.4714791,-39.98407808,134.55943082,-135.88441782),q=(.24,.58),s=(.7,1.),pm=42.066542469172*.309838295393634))
def head(c,q,s): a,b,d=CL[c]['h']; return a*s*s+b*q*s+d*q*q
def power(c,q,s): p=CL[c]['p']; return p[0]*s**3+p[1]*q*s*s+p[2]*q*q*s+p[3]*q**3
def speed(c,q,h): a,b,d=CL[c]['h']; return (-b*q+np.sqrt(np.maximum(b*b*q*q-4*a*(d*q*q-h),0)))/(2*a)
H0={1:lambda Q,x:11+x+5*Q*Q,2:lambda Q,x:30+x+4*Q*Q,3:lambda Q,x:13+x+5*Q*Q}
CFG={1:[(1,),(2,),(3,)],2:[(1,0),(2,0),(0,1),(0,2),(1,1),(1,2),(2,1),(2,2)],3:[(1,),(2,)]}
def P(k,cfg,Q,x,tol=0.):
    """least power (value, violation measure of the limits: <=0 means allowed). limits relaxed by tol in the returned flag"""
    Q=np.asarray(Q,float); x=np.asarray(x,float); h0=H0[k](Q,x)
    def one(c,n,h,q): s=speed(c,q,h); return n*power(c,q,s),s
    if k in(1,3) or 0 in cfg:
        c={1:'A',3:'D'}.get(k) or ('B' if cfg[0] else 'C'); n=max(cfg); q=Q/n; L=CL[c]; s=speed(c,q,h0)
        if k==2: s=np.maximum(s,L['s'][0])                                  # valve: pump may give more head
        p=power(c,q,s); v=np.maximum.reduce([L['q'][0]-q,q-L['q'][1],s-L['s'][1],(p-L['pm'])/40]); 
        if k!=2: v=np.maximum(v,L['s'][0]-s)
        return n*p,v
    na,nb=cfg; La,Lb=CL['B'],CL['C']
    lo=np.maximum(La['q'][0],(Q-nb*Lb['q'][1])/na); hi=np.minimum(La['q'][1],(Q-nb*Lb['q'][0])/na); bad=hi<lo; lo2=np.where(bad,(lo+hi)/2,lo); hi2=np.where(bad,(lo+hi)/2,hi)
    def f(qa):
        qb=(Q-na*qa)/nb; h=np.maximum.reduce([h0,head('B',qa,La['s'][0]),head('C',qb,Lb['s'][0])]); sa,sb=speed('B',qa,h),speed('C',qb,h); pa,pb=power('B',qa,sa),power('C',qb,sb)
        v=np.maximum.reduce([sa-1,sb-1,(pa-La['pm'])/40,(pb-Lb['pm'])/40]); return na*pa+nb*pb,v
    a,b=lo2.copy(),hi2.copy(); g=(math.sqrt(5)-1)/2                          # smallest possible limit violation (quasi-convex in qa)
    for _ in range(40):
        c_,d_=b-g*(b-a),a+g*(b-a); m=f(c_)[1]<f(d_)[1]; a,b=np.where(m,a,c_),np.where(m,d_,b)
    qv=(a+b)/2; pv,vv=f(qv); vmin=np.maximum(vv,np.where(bad,lo-hi,-1.))
    M=41; best=None; T=np.linspace(0,1,M); V=np.array([ (lambda r:np.where(r[1]<=tol,r[0],1e6+1e6*r[1]))(f(lo2+t*(hi2-lo2))) for t in T]); i=V.argmin(0)
    a=lo2+(hi2-lo2)*T[np.maximum(i-1,0)]; b=lo2+(hi2-lo2)*T[np.minimum(i+1,M-1)]; g=(math.sqrt(5)-1)/2; pen=lambda q:(lambda r:np.where(r[1]<=tol,r[0],1e6+1e6*r[1]))(f(q))
    c_,d_=b-g*(b-a),a+g*(b-a); fc,fd=pen(c_),pen(d_)
    for _ in range(38):
        m=fc<fd; a,b=np.where(m,a,c_),np.where(m,d_,b); c_,d_=b-g*(b-a),a+g*(b-a); fc,fd=pen(c_),pen(d_)
    q=np.where(np.minimum(fc,fd)<=V.min(0),np.where(fc<fd,c_,d_),lo2+(hi2-lo2)*T[i]); p,v=f(q); q=np.where(v<=tol,q,qv); p,v=f(q); return p,vmin
TAR=None
def data(T):
    from wno import read,split
    Pm=read('waterno2_%02d'%T); w=[]; D=[]
    for k in range(Pm.m):
        J={j:float(c) for j,c in dict(Pm.J[k]).items() if c}
        if Pm.con[k][0]!='n': continue
        if len(J)==5 and Pm.cu[k]==0 and any(abs(c+7.28623839)<1e-9 for c in J.values()): w.append([(-c,j) for j,c in J.items() if -.5<c<0][0])
        if len(J)==1 and Pm.cl[k]==Pm.cu[k] and .2<Pm.cl[k]<1: D.append(float(Pm.cl[k]))
    assert len(w)==3*T and len(D)==T; w=[c for c,_ in w[:T]]+[]; return Pm,[1/c for c in w],D
