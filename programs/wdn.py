"""wdn.py : branch and bound on the pipe flows for 'water'. Pipe cost = A*(q^2/D)^b with D = head loss along the flow (q>0): concave in q, convex in D.
Cuts a+b*q+c*D valid at q=l and q=u for all D>0 are valid in between. Lower bounds from an LP over (q,h,cost); usage: wdn.py [target_gap seconds proc_id nproc]"""
from nl import *; import highspy,heapq,time
P=read('water'); inf=highspy.kHighsInf; E=14; ex=5.33; be=1.29
K=np.zeros(E); hi=[0]*E; hj=[0]*E
def num(e): return float(e[1])
for k in range(E):   # rows: -(K*|q|*q/d^5.33)+h_a-h_b=0
    x=[0.]*P.n; x[k]=1.; x[14+k]=1.; K[k]=-ev(P.con[k],x,P); hi[k]=[j for j,c in P.J[k].items() if c==1][0]; hj[k]=[j for j,c in P.J[k].items() if c==-1][0]
cr=[k for k in range(P.m) if P.con[k] and 39 in P.J[k] and P.J[k][39]==1][0]; C=np.zeros(E); z=[0.]*P.n
for e in range(E): z2=list(z); z2[14+e]=1.; C[e]=-ev(P.con[cr],z2,P)
b=be/ex; A=C*K**b; FL=C*.15**be; dmin,dmax=.15,2.; Kmax=K/dmin**ex; Kmin=K/dmax**ex   # D in [Kmin q^2, Kmax q^2]
lin=[k for k in range(P.m) if not P.con[k] or P.con[k][0]=='n']
UB=904.9021593429151
def cut(e,l,u,q,D):
    """best linear minorant a+bq+cD of A q^(2b) D^(-b), valid on [l,u] x (0,inf), at (q,D); 0<=l<u"""
    D=max(D,1e-7); t=(q-l)/(u-l); Fl,Fu=A[e]*l**(2*b),A[e]*u**(2*b)
    # conj: min_D F D^-b + g D (g=-c>0) = k(b) F^(1/(1+b)) g^(b/(1+b))
    kb=(1+b)*b**(-b/(1+b)); p=1/(1+b); S=((1-t)*Fl**p+t*Fu**p)*kb; r=b/(1+b)
    if S<=0: return None
    g=(S*r/D)**(1/(1-r)); vl=kb*Fl**p*g**r; vu=kb*Fu**p*g**r; B=(vu-vl)/(u-l); return vl-B*l,B,-g
class Node: pass
class LP:
    def __init__(s):
        h=s.h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); s.nv=P.n+E   # + pipe cost vars
        for j in range(P.n): h.addVar(max(P.lb[j],-inf),min(P.ub[j],inf))
        for e in range(E): h.addVar(FL[e],inf); h.changeColCost(P.n+e,1.)
        for v in list(range(28,38)): h.changeColBounds(v,max(P.lb[v],-inf),400.)
        h.changeColCost(38,10.); h.changeColCost(40,10.)
        for k in lin: ix=[j for j,c in P.J[k].items() if c]; s.row(ix,[P.J[k][j] for j in ix],P.cl[k],P.cu[k])
        s.base=h.getNumRow(); 
    def row(s,ix,v,l,u): s.h.addRow(max(l,-inf),min(u,inf),len(ix),np.array(ix,dtype=np.int32),np.array(v,float))
    def solve(s,l,u,cut0,ubv,rounds=12,tree=None):
        """l,u: flow boxes (sign fixed or straddling 0); s1,s2 boxes l[14],u[14],...; returns value,x,cuts"""
        h=s.h; n=h.getNumRow()
        if n>s.base: h.deleteRows(n-s.base,np.arange(s.base,n,dtype=np.int32))
        for e in range(E): h.changeColBounds(e,l[e],u[e])
        for i,v in enumerate((30,31)): h.changeColBounds(v,l[14+i],u[14+i])
        for i,v in enumerate((28,29)): h.changeColBounds(v,l[16+i],u[16+i])
        for v in range(32,38): h.changeColBounds(v,P.lb[v],max(u[16],u[17]))
        for e in range(E):
            a,bb=hi[e],hj[e]
            if l[e]>=0: sg,ql,qu=1,l[e],u[e]
            elif u[e]<=0: sg,ql,qu=-1,-u[e],-l[e]
            else:  # both signs: |D| <= Kmax*max^2
                
                s.row([a,bb],[1.,-1.],-Kmax[e]*l[e]**2,Kmax[e]*u[e]**2); hm=max(u[16],u[17]); ua=u[16+a-28] if a<30 else hm; ub_=hm if bb>=30 else u[16+bb-28]; la=l[16+a-28] if a<30 else P.lb[a]; lb_=P.lb[bb]
                D1=min(ua-lb_,Kmax[e]*u[e]**2); D2=min(ub_-la,Kmax[e]*l[e]**2)
                if tree is not None and e not in tree:
                    # D=Kmax q|q| on [l,u] with l<0<u: secants through 0 bound the S-shape: for q>0 D<=Kmax u q , for q<0 D>=Kmax|l| q -> joint linear relaxation
                    lo_,up_=l[e],u[e]; sl=Kmax[e]*max(-lo_,up_)
                    s.row([a,bb,e],[1.,-1.,-Kmax[e]*up_],-inf,Kmax[e]*up_*0+Kmax[e]*max(0.,(lo_*lo_*0)+ (up_*(-lo_)-lo_*lo_ if up_>-lo_ else 0.)) if False else 1e9)
                    q0=lo_*(1-2**.5); t_=min(q0,up_); m=(Kmax[e]*t_*t_+Kmax[e]*lo_*lo_)/(t_-lo_) if q0<=up_ else (Kmax[e]*up_*up_+Kmax[e]*lo_*lo_)/(up_-lo_); s.row([a,bb,e],[1.,-1.,-m],-Kmax[e]*lo_*lo_-m*lo_,inf)
                    q1=up_*(1-2**.5); t2=max(q1,lo_); m2=(Kmax[e]*up_*up_+Kmax[e]*t2*t2)/(up_-t2); s.row([a,bb,e],[1.,-1.,-m2],-inf,Kmax[e]*up_*up_-m2*up_)
                    continue
                if D1>0: s.row([P.n+e,e],[1.,-A[e]*u[e]**(2*b-1)*D1**-b],0.,inf)
                else: h.changeColBounds(e,l[e],0.)
                if D2>0: s.row([P.n+e,e],[1.,A[e]*(-l[e])**(2*b-1)*D2**-b],0.,inf)
                else: h.changeColBounds(e,0.,u[e])
                continue
            s.row([a,bb,e],[sg,-sg,-sg*Kmax[e]*(ql+qu)],-inf,-Kmax[e]*ql*qu)          # D<=secant of Kmax q^2
            Kq=Kmin[e] if tree is None or e in tree else Kmax[e]
            for q in (ql,qu,(ql+qu)/2,(3*ql+qu)/4,(ql+3*qu)/4): s.row([a,bb,e],[sg,-sg,-sg*2*Kq*q],-Kq*q*q,inf)
        # pump cost x38 = 1.02 s1 (h1-6.5) + 1.02 s2 (h2-3.25): McCormick
        w=[]
        for i,(sv,hv,h0) in enumerate(((30,28,6.5),(31,29,3.25))):
            sl,su,hl,hu=l[14+i],u[14+i],l[16+i]-h0,u[16+i]-h0; w.append((sl,su,hl,hu,sv,hv,h0))
        for p1 in (0,1):
            for p2 in (0,1):
                ix=[38];v=[1.];r=0.
                for (sl,su,hl,hu,sv,hv,h0),pp in zip(w,(p1,p2)):
                    ss,hh=(sl,hl) if pp==0 else (su,hu); ix+=[sv,hv]; v+=[-1.02*hh,-1.02*ss]; r+=-1.02*ss*(hh+h0)
                s.row(ix,v,r,inf)
        cuts=list(cut0)
        for c in cuts: s.addcut(c)
        last=-1e9
        for it in range(rounds):
            h.run(); st=h.getModelStatus()
            if st==highspy.HighsModelStatus.kInfeasible: return 1e9,None,cuts
            if st!=highspy.HighsModelStatus.kOptimal: h.clearSolver(); h.run(); st=h.getModelStatus()
            if st==highspy.HighsModelStatus.kInfeasible: return 1e9,None,cuts
            if st!=highspy.HighsModelStatus.kOptimal: return last if last>0 else 0.,None,cuts
            v=h.getInfo().objective_function_value; x=np.array(h.getSolution().col_value); 
            if v>=ubv or v-last<1e-6*ubv and it>2: return v,x,cuts
            last=v; new=0
            for e in range(E):
                if l[e]<0<u[e] or (tree is not None and e not in tree): continue
                sg,ql,qu=(1,l[e],u[e]) if l[e]>=0 else (-1,-u[e],-l[e]); D=sg*(x[hi[e]]-x[hj[e]]); q=min(max(sg*x[e],ql),qu)
                if qu-ql<1e-12: continue
                c=cut(e,ql,qu,q,D)
                if c and c[0]+c[1]*q+c[2]*D>x[P.n+e]+1e-5: c=(e,sg)+c; cuts.append(c); s.addcut(c); new+=1
            if not new: return v,x,cuts
        return v,x,cuts
    def addcut(s,c): e,sg,a,B,g=c; s.row([P.n+e,e,hi[e],hj[e]],[1.,-B*sg,-g*sg,g*sg],a,inf)
def truecost(x):
    """pipe cost at the LP's flows and heads (not nec. feasible for d bounds) - used to pick the branching pipe"""
    c=np.zeros(E)
    for e in range(E): D=abs(x[hi[e]]-x[hj[e]]); c[e]=max(FL[e],A[e]*(x[e]**2/max(D,1e-9))**b)
    return c
def branch(l,u,x):
    c=truecost(x); best=(-1.,None)
    for e in range(E):
        if l[e]<0<u[e]: sc=(FL[e]+20)*min(-l[e],u[e]) if abs(x[e])<1e-9 else c[e]-x[P.n+e]+.01*min(-l[e],u[e]); pt=0.
        else:
            sc=c[e]-x[P.n+e]; D=(x[hi[e]]-x[hj[e]])*(1 if l[e]>=0 else -1); sc=max(sc,50*max(0.,D-Kmax[e]*x[e]**2)); pt=min(max(x[e],l[e]+.15*(u[e]-l[e])),u[e]-.15*(u[e]-l[e]))
        if sc>best[0] and u[e]-l[e]>1e-9: best=(sc,(e,pt))
    pg=[10*1.02*(x[30]*(x[28]-6.5)+x[31]*(x[29]-3.25))-10*x[38]]
    if pg[0]>best[0]:
        w=[(u[14+i]-l[14+i])*(u[16+i]-l[16+i]) for i in (0,1)]; i=int(np.argmax(w)); r=[(u[14+i]-l[14+i])/2.5,(u[16+i]-l[16+i])/25.]; t=14+i if r[0]>=r[1] else 16+i; v=x[30+i] if t<16 else x[28+i]; best=(pg[0],(t,min(max(v,l[t]+.2*(u[t]-l[t])),u[t]-.2*(u[t]-l[t]))))
    return best[1]
