"""Circle(s)+convex polygon packing in a min-area box, compact disjunctive model (SCIP).
Convex P,Q are disjoint iff one edge line of P or of Q separates them; circle (a,r) vs P: some edge offset by r separates, or a lies in the normal cone of a vertex at distance >= r."""
import sys,time,math,json; from pyscipopt import Model,quicksum
def model(V,polys,circ,Wl,Wu,Hu,AT,TL,quiet=True,sym=True):
    nV=len(V); E=[(V[k],V[(k+1)%nV]) for k in range(nV)]; nr=[]; hh=[]
    ar=sum(a[0]*b[1]-a[1]*b[0] for a,b in E)/2; assert ar>0
    for a,b in E: L=math.hypot(b[0]-a[0],b[1]-a[1]); n=((b[1]-a[1])/L,-(b[0]-a[0])/L); nr.append(n); hh.append(n[0]*a[0]+n[1]*a[1])
    R=max(math.hypot(*v) for v in V); m=Model(); 
    if quiet: m.hideOutput()
    Hl=2*max(circ); W=m.addVar('W',lb=Wl,ub=Wu); H=m.addVar('H',lb=Hl,ub=Hu); D=math.hypot(Wu,Hu)
    cx=[];cy=[];c=[];s=[]
    for i in range(polys):
        cx.append(m.addVar(lb=0,ub=Wu)); cy.append(m.addVar(lb=0,ub=Hu)); c.append(m.addVar(lb=-1,ub=1)); s.append(m.addVar(lb=-1,ub=1)); m.addCons(c[i]*c[i]+s[i]*s[i]==1)
        for v in V: X=cx[i]+v[0]*c[i]-v[1]*s[i]; Y=cy[i]+v[0]*s[i]+v[1]*c[i]; m.addCons(X>=0); m.addCons(X<=W); m.addCons(Y>=0); m.addCons(Y<=H)
    C=[]
    for r in circ: x=m.addVar(lb=r,ub=Wu-r); y=m.addVar(lb=r,ub=Hu-r); m.addCons(x<=W-r); m.addCons(y<=H-r); C.append((x,y,r))
    if sym: x,y,r=C[0]; m.addCons(2*x<=W); m.addCons(2*y<=H); [m.addCons(cx[i]<=cx[i+1]) for i in range(polys-1)]; m.addCons(H<=W)
    def loc(i,dx,dy,B):      # vector (dx,dy) in frame of polygon i
        a=m.addVar(lb=-B,ub=B); b=m.addVar(lb=-B,ub=B); m.addCons(a==c[i]*dx+s[i]*dy); m.addCons(b==c[i]*dy-s[i]*dx); m.addCons(a*a+b*b==dx*dx+dy*dy); return a,b
    def dvar(e,B): d=m.addVar(lb=-B,ub=B); m.addCons(d==e); return d
    nb=0
    for (x,y,r) in C:
        for i in range(polys):
            dx=dvar(x-cx[i],Wu); dy=dvar(y-cy[i],Hu); a,b=loc(i,dx,dy,D); m.addCons(dx*dx+dy*dy>=(min(hh)+r)**2); z=[]
            for k in range(nV):
                t=m.addVar(vtype='B'); z.append(t); M=hh[k]+r+D; m.addCons(nr[k][0]*a+nr[k][1]*b>=hh[k]+r-M*(1-t))
            for k in range(nV):   # vertex k between edges k-1 and k
                t=m.addVar(vtype='B'); z.append(t); v=V[k]; e0,e1=nr[k-1],nr[k]; m.addCons((a-v[0])*(a-v[0])+(b-v[1])*(b-v[1])>=r*r*t)
                # normal cone of vertex: component along edge k-1 direction >=0 and along edge k direction <=0
                p=V[k-1]; q=V[(k+1)%nV]; l0=math.hypot(v[0]-p[0],v[1]-p[1]); l1=math.hypot(q[0]-v[0],q[1]-v[1]); M=D+R
                m.addCons(((v[0]-p[0])*(a-v[0])+(v[1]-p[1])*(b-v[1]))/l0>=-M*(1-t)); m.addCons(((q[0]-v[0])*(a-v[0])+(q[1]-v[1])*(b-v[1]))/l1<=M*(1-t))
            m.addCons(quicksum(z)==1); nb+=len(z)
    for i in range(polys):
        for j in range(i+1,polys):
            dx=dvar(cx[j]-cx[i],Wu); dy=dvar(cy[j]-cy[i],Hu); m.addCons(dx*dx+dy*dy>=(2*min(hh))**2)
            cd=m.addVar(lb=-1,ub=1); sd=m.addVar(lb=-1,ub=1); m.addCons(cd==c[i]*c[j]+s[i]*s[j]); m.addCons(sd==c[i]*s[j]-s[i]*c[j]); m.addCons(cd*cd+sd*sd==1); z=[]
            a,b=loc(i,dx,dy,D); e,f=loc(j,dx,dy,D)      # i's frame: polygon j sits at (a,b) rotated by (cd,sd); j's frame: polygon i sits at (-e,-f) rotated by (cd,-sd)
            for k in range(nV):
                M=hh[k]+D+R
                t=m.addVar(vtype='B'); z.append(t); [m.addCons(nr[k][0]*(a+v[0]*cd-v[1]*sd)+nr[k][1]*(b+v[0]*sd+v[1]*cd)>=hh[k]-M*(1-t)) for v in V]
                t=m.addVar(vtype='B'); z.append(t); [m.addCons(nr[k][0]*(-e+v[0]*cd+v[1]*sd)+nr[k][1]*(-f-v[0]*sd+v[1]*cd)>=hh[k]-M*(1-t)) for v in V]
            m.addCons(quicksum(z)==1); nb+=len(z)
    A=m.addVar('A',lb=0,ub=AT); m.addCons(A==W*H); m.setObjective(A); m.setParam('limits/time',TL); m.setParam('numerics/feastol',1e-7); m.setParam('parallel/maxnthreads',1)
    return m,dict(W=W,H=H,cx=cx,cy=cy,c=c,s=s,C=C)
if __name__=='__main__':
    V=[(-5/6,-.75),(1/6,-.75),(2/3,-.25),(2/3,.25),(1/6,.75),(-5/6,.75)]; Wl,Wu,AT,TL=map(float,sys.argv[1:5])
    m,v=model(V,2,[1.2],Wl,Wu,min(Wu,4,AT/Wl),AT,TL,quiet=len(sys.argv)<6); t=time.time(); m.optimize(); print('W [%.4f,%.4f] AT %.6f'%(Wl,Wu,AT),m.getStatus(),'dual',m.getDualbound(),'nodes',m.getNTotalNodes(),'%.0fs'%(time.time()-t))
    if m.getNSols(): print('point',m.getObjVal(),'W,H',m.getVal(v['W']),m.getVal(v['H']),'polys',[tuple(round(m.getVal(q[i]),5) for q in (v['cx'],v['cy'],v['c'],v['s'])) for i in range(2)],'circle',[round(m.getVal(q),5) for q in v['C'][0][:2]])
