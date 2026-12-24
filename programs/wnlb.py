"""lower bound for waternd_*: classes disaggregated per pipe and direction; loss curves by perspective tangents; energy identity  sum q*dh = sum_sources H Q - sum d h  (linear) used as convex cut. LP outer approximation."""
import numpy as np,sys,time,highspy
inf=highspy.kHighsInf; EXP=1.852; p=EXP+1; pc=1+1/EXP
def readnet(f):
    t=iter(open(f).read().split()); N,M,C=(int(next(t)) for _ in range(3)); nd=[(float(next(t)),float(next(t)),float(next(t)),int(next(t))) for _ in range(N)]; P=[(int(next(t)),int(next(t)),float(next(t)),float(next(t)),[float(next(t)) for _ in range(C)],[float(next(t)) for _ in range(C)]) for _ in range(M)]; return N,M,C,nd,P
class Model:
    def __init__(s,f,threads=1,tight=None):
        s.N,s.M,s.C,s.nd,s.P=readnet(f); tg=tight or {}; s.nd=[(d,max(l,tg.get(('h',i),(-1e9,1e9))[0]),min(u,tg.get(('h',i),(-1e9,1e9))[1]),fx) for i,(d,l,u,fx) in enumerate(s.nd)]; s.V=[];s.R=[]; v=lambda l,u,c=0.:(s.V.append((l,u,c)),len(s.V)-1)[1]
        s.h=[v(l,u) for d,l,u,fx in s.nd]; s.Q={i:v(-inf,inf) for i in range(s.N) if s.nd[i][3]}; bal=[{} for _ in range(s.N)]; en={}; s.it=[]; s.z={}
        for e,(a,b,K,vf,ar,co) in enumerate(s.P):
            one={};dr={};ha,hb=s.nd[a],s.nd[b]
            for d in (0,1):
                H=(ha[2]-hb[1]) if d==0 else (hb[2]-ha[1])
                H=min(H,tg.get(('y',e,d),1e9))
                if H<=0 or tg.get(('off',e,d)): continue
                for k in range(s.C):
                    if tg.get(('no',e,d,k)): continue
                    r=1/(K*ar[k]**2.435); qm=min(vf*ar[k],(H/r)**(1/EXP),tg.get(('q',e,d),1e9)); ym=r*qm**EXP; z,q,y,E1,E2=v(0,1,co[k]),v(0,inf),v(0,inf),v(0,inf),v(0,inf); one[z]=1.; s.z[e,d,k]=z; sg=1 if d==0 else -1
                    s.R+=[(-inf,0,{q:1.,z:-qm}),(-inf,0,{y:1.,q:-r*qm**(EXP-1)})]; dr[y]=sg; bal[a][q]=bal[a].get(q,0)-sg; bal[b][q]=bal[b].get(q,0)+sg; en[E1]=1.; en[E2]=1.; s.it.append((r,z,q,y,E1,E2,qm,ym))
            s.R.append((1,1,one)); dr[s.h[a]]=dr.get(s.h[a],0)-1.; dr[s.h[b]]=dr.get(s.h[b],0)+1.; s.R.append((0,0,dr))
        rhs=0.
        for i in range(s.N):
            J=bal[i]
            if s.nd[i][3]: J=dict(J); J[s.Q[i]]=1.; s.R.append((0,0,J)); en[s.Q[i]]=-s.nd[i][1]   # Q = outflow of source = -(net inflow)
            else: s.R.append((s.nd[i][0],s.nd[i][0],J)); en[s.h[i]]=en.get(s.h[i],0)+s.nd[i][0]
        s.R.append((-inf,0,en))    # sum E1+E2 <= sum H Q - sum d h
        for r,z,q,y,E1,E2,qm,ym in s.it:
            for f_ in (.15,.4,.7,1.): s.cut(r,z,q,y,E1,E2,f_*qm,f_**EXP*ym)
        s.H=h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',threads); n=len(s.V); h.addVars(n,np.array([a[0] for a in s.V],float),np.array([a[1] for a in s.V],float)); h.changeColsCost(n,np.arange(n,dtype=np.int32),np.array([a[2] for a in s.V],float)); s.flush()
    def cut(s,r,z,q,y,E1,E2,q0,y0):
        if q0>0: s.R.append((0,inf,{E1:1.,q:-r*q0**(p-1),z:r*(p-1)/p*q0**p})); s.R.append((0,inf,{y:1.,q:-EXP*r*q0**(EXP-1),z:(EXP-1)*r*q0**EXP}))
        if y0>0: g=r**(-1/EXP); s.R.append((0,inf,{E2:1.,y:-g*y0**(pc-1),z:g*(pc-1)/pc*y0**pc}))
    def flush(s):
        st=[0];ix=[];va=[]
        for l,u,J in s.R:
            for j,c in J.items(): ix.append(j);va.append(c)
            st.append(len(ix))
        s.H.addRows(len(s.R),np.array([r[0] for r in s.R],float),np.array([r[1] for r in s.R],float),len(ix),np.array(st[:-1],dtype=np.int32),np.array(ix,dtype=np.int32),np.array(va,float)); s.R=[]
    def sep(s,x,tol=1e-6):
        n=0
        for r,z,q,y,E1,E2,qm,ym in s.it:
            zz=x[z]
            if zz<1e-7: continue
            q0=min(x[q]/zz,qm); y0=min(x[y]/zz,ym*1.0000001); f1=r*q0**p/p*zz; f2=r**(-1/EXP)*y0**pc/pc*zz
            if f1+f2-x[E1]-x[E2]>tol or r*q0**EXP*zz-x[y]>tol: s.cut(r,z,q,y,E1,E2,q0,y0); n+=1
        return n
    def solve(s): s.H.run(); return s.H.modelStatusToString(s.H.getModelStatus()),s.H.getInfo().objective_function_value,np.array(s.H.getSolution().col_value)
if __name__=='__main__':
    m=Model(sys.argv[1],2); t=time.time()
    for it in range(60):
        st,v,x=m.solve(); n=m.sep(x); print(it,st,'%.4f'%v,'cuts',n,'%.0fs'%(time.time()-t),flush=True)
        if not n or time.time()-t>float(sys.argv[2]): break
        m.flush()
    fr=sum(1 for z in m.z.values() if 1e-6<x[z]<1-1e-6); print('fractional class variables',fr)
