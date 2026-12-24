"""waternd_blacksburg: exact convex reformulation.  Pipe p, direction s, diameter d: binary y, flow Q (L/s), head drop D (m).
 Head loss D=K_d Q^a (a=1.852).  Since Q*D <= K Q^(a+1)/(a+1) + a/(a+1) K^(-1/a) D^(1+1/a) with equality only on the curve, the single convex row
   sum(e+f) <= sum(demand*pressure drop from the source)   [= sum Q*D by flow balance]   forces every pipe onto its curve.
 Everything is outer-approximated by tangents scaled with the binary (perspective), so every MIP bound is valid.   usage: wb.py seconds threads"""
import sys,re,time,numpy as np,highspy
a=1.852; t=open('data/minlplib/x_gms/waternd_blacksburg.gms').read(); R={n:re.sub(r'\s+','',b) for n,b in re.findall(r'^(e\d+)\.\. *(.*?);',t,re.M|re.S)}
def lin(s):
    d={}
    for sg,c,v in re.findall(r'([-+]?)(?:(\d+\.?\d*(?:E[-+]?\d+)?)\*)?([xb]\d+|objvar)',s): d[v]=(-1. if sg=='-' else 1.)*(float(c) if c else 1.)
    return d
cost={k:-v for k,v in lin(R['e1'].split('=')[0]).items() if k!='objvar'}; bal=[]; pipe={}; area={}
for n,b in R.items():
    if n=='e1': continue
    l,r=re.split(r'=[ELG]=',b)
    if b.startswith('SignPower'):
        m=re.fullmatch(r'SignPower\((x\d+),1.852\)-([\d.E+-]+)\*\(1.27323954473516\*(x\d+)\)\*\*2.435\*\((x\d+)-(x\d+)\)',l); assert m,l; pipe[m[1]]=(float(m[2]),m[3],m[4],m[5])
    elif 2<=int(n[1:])<=31: bal.append((lin(l),float(r)))
    elif '=E=' in b and l.startswith('x') and n!='e1' and float(r)==0 and 'b' in l: d=lin(l); A=[v for v in d if v[0]=='x']; assert len(A)==1 and d[A[0]]==1; area[A[0]]={v:-c for v,c in d.items() if v[0]=='b'}
    elif '=E=' in b and l.startswith('b'): assert float(r)==1 and set(lin(l).values())=={1.}
    else: d=lin(l); q=[v for v in d if v in ['x%d'%i for i in range(32,67)]][0]; A=[v for v in d if v!=q][0]; assert d[q]==1 and abs(d[A])==2 and float(r)==0
B={}
for v,k,z in re.findall(r'(x\d+)\.(lo|up|fx) *= *([-\d.E+]+)',t): B.setdefault(v,{})[k]=float(z)
FX={b:int(z) for b,z in re.findall(r'(b\d+)\.fx *= *(\d+)',t)}; assert set(FX.values())=={1} and len(re.findall(r'\.fx *=',t))==len(FX)+1
for A in area:      # existing pipes: the diameter is fixed in the source
    k_=[d for d in area[A] if d in FX]; assert len(k_)<=1
    if k_: area[A]={k_[0]:area[A][k_[0]]}
src='x1'; H0=B[src]['fx']; nodes=['x%d'%i for i in range(1,32)]; assert len(pipe)==35 and len(bal)==30
# match each balance row with a node: signs of pipe ends (in minus out = demand)
inc={v:{} for v in nodes}
for q,(C,A,i,j) in pipe.items(): inc[i][q]=1.; inc[j][q]=-1.          # out +, in -
dem={}
for d,r in bal:
    m=[v for v in nodes if inc[v]==d]; assert len(m)==1,(d,m); assert r<=0; dem[m[0]]=-r*1000
assert src not in dem and len(dem)==30; PQ=list(pipe); 
def K(q,d): C,A,i,j=pipe[q]; return 1/(C*(4/np.pi*area[A][d])**2.435)*1e-3**a       # metres per (L/s)^a
if __name__=='__main__':
    TL=float(sys.argv[1]); th=int(sys.argv[2]); t0=time.time(); U=118251.0932; h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',th); inf=highspy.kHighsInf
    n=0; 
    def var(l,u,c=0.,integ=False):
        global n; h.addCol(c,l,u,0,[],[]); n+=1
        if integ: h.changeColIntegrality(n-1,highspy.HighsVarType.kInteger)
        return n-1
    def row(l,u,d): h.addRow(l,u,len(d),np.array(list(d),dtype=np.int32),np.array(list(d.values()),dtype=float))
    p={v:var(H0-B[v]['up'],H0-B[v]['lo']) for v in dem}; p[src]=var(0,0); Y={};E={};cp={}; bd={}
    for q in PQ:
        C,A,i,j=pipe[q]; J=sorted(area[A],key=lambda b:area[A][b]); su={}; dq={}; dd={i:-1.,j:1.}; bd[q]=J
        for s in (1,-1):
            for d in J:
                Qm=2000*area[A][d]; y=var(0,1,cost[d],True); x=var(0,Qm); D=var(0,60.); e=var(0,inf); f=var(0,inf); k=K(q,d); Y[q,s,d]=(y,x,D,e,f,k,Qm); su[y]=1.; row(-inf,0,{x:1.,y:-Qm}); row(-inf,0,{D:1.,x:-k*Qm**(a-1)})
        row(1,1,su); row(0,0,{p[j]:1.,p[i]:-1.,**{Y[q,s,d][2]:-float(s) for s in (1,-1) for d in J}})
    for v in dem:
        r={}
        for q,c in inc[v].items():
            for s in (1,-1):
                for d in bd[q]: r[Y[q,s,d][1]]=-c*s
        row(dem[v],dem[v],r)
    r={}
    for z in Y.values(): r[z[3]]=1.; r[z[4]]=1.
    for v in dem: r[p[v]]=-dem[v]
    row(-inf,0,r); row(-inf,U+.01,{z[0]:cost[key[2]] for key,z in Y.items()}); nc=0; b=1+1/a
    def tan(key,Q0,D0,what='pef'):
        global nc; y,x,D,e,f,k,Qm=Y[key]
        if Q0>0 and 'p' in what: row(-inf,0,{x:k*a*Q0**(a-1),y:-k*(a-1)*Q0**a,D:-1.}); nc+=1
        if Q0>0 and 'e' in what: row(-inf,0,{x:k*Q0**a,y:-k*Q0**(a+1)*(1-1/(a+1)),e:-1.}); nc+=1
        if D0>0 and 'f' in what: c=a/(a+1)*k**(-1/a); row(-inf,0,{D:c*b*D0**(b-1),y:-c*(b-1)*D0**b,f:-1.}); nc+=1
    for key,z in Y.items():
        for g in (.1,.3,.6,1.): Q0=g*z[6]; tan(key,Q0,min(z[5]*Q0**a,60.))
    # check: the listed design satisfies every row
    def sep(x,tol):
        m=0
        for key,(y,X,D,e,f,k,Qm) in Y.items():
            yy=x[y]
            if yy<1e-6: continue
            Q0,D0=x[X]/yy,x[D]/yy
            if yy*k*Q0**a-x[D]>tol: tan(key,Q0,0,'p'); m+=1
            if yy*k*Q0**(a+1)/(a+1)-x[e]>tol: tan(key,Q0,0,'e'); m+=1
            if D0>0 and yy*a/(a+1)*k**(-1/a)*D0**b-x[f]>tol: tan(key,0,D0,'f'); m+=1
        return m
    ty=[z[0] for z in Y.values()]
    for y in ty: h.changeColIntegrality(y,highspy.HighsVarType.kContinuous)
    for it in range(60):
        h.run(); x=h.getSolution().col_value; o=h.getInfo().objective_function_value; m=sep(x,1e-5)
        if it%6==0 or m==0: print('LP round',it,h.getModelStatus(),'bound %.4f'%o,'cuts',m,'%.0fs'%(time.time()-t0),flush=True)
        if m==0: break
    # range tightening: for each choice (pipe, direction, diameter) force y=1 and bound cost, flow and head drop
    CO=np.zeros(n); 
    for key,z in Y.items(): CO[z[0]]=cost[key[2]]
    allc=np.arange(n,dtype=np.int32); live=set(Y); Rg={k:[0.,z[6],0.,60.] for k,z in Y.items()}; TT=float(sys.argv[3]) if len(sys.argv)>3 else 60.
    def solve(c,want=None):
        h.changeColsCost(n,allc,np.asarray(c,dtype=float)); h.run(); st=h.getModelStatus()
        if st==highspy.HighsModelStatus.kInfeasible: return np.inf
        if st!=highspy.HighsModelStatus.kOptimal: return None
        return h.getInfo().objective_function_value
    def unit(j,v): c=np.zeros(n); c[j]=v; return c
    t1=time.time(); rd=0; done=False
    while time.time()-t1<TT and not done:
        gone=0; shr=0.; before=len(live)
        for key in sorted(live,key=lambda k:PQ.index(k[0])):
            if time.time()-t1>TT: done=True; break
            y,X,D,e,f,k,Qm=Y[key]; h.changeColBounds(y,1.,1.); o=solve(CO)
            if o is not None and o>U+.02:
                h.changeColBounds(y,0.,0.); live.discard(key); gone+=1; continue
            g=Rg[key]; w0=g[1]-g[0]
            lo=solve(unit(X,1.)); hi=solve(unit(X,-1.))
            if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
                g[0]=max(g[0],lo-1e-6*(1+abs(lo))); g[1]=min(g[1],-hi+1e-6*(1+abs(hi)))
                # head drop lies on the curve, so its range follows from the flow range
                ql,qh=max(g[0],0.),g[1]; h.changeColBounds(y,0.,1.)
                if g[1]-g[0]<.98*w0:
                    row(-inf,0,{X:1.,y:-qh}); row(0,inf,{X:1.,y:-ql}); dl,dh=k*ql**a,k*qh**a
                    if qh>ql: m_=(dh-dl)/(qh-ql); row(-inf,1e-9,{D:1.,X:-m_,y:-(dl-m_*ql)*(1+1e-12)})
                    row(0,inf,{D:1.,y:-dl*(1-1e-9)})
                    for w in (0.,.5,1.):
                        Q0=ql+w*(qh-ql); 
                        if Q0>1e-9: tan(key,Q0,k*Q0**a)
                    shr+=1
            else: h.changeColBounds(y,0.,1.)
        for it in range(8):
            o=solve(CO); 
            if o is None or not np.isfinite(o) or sep(h.getSolution().col_value,1e-5)==0: break
        rd+=1; print('  tighten round',rd,'choices left',len(live),'removed',gone,'narrowed',int(shr),'bound %.2f'%(o if o is not None else np.nan),'%.0fs'%(time.time()-t0),flush=True)
        if gone==0 and shr<5: break
    h.changeColsCost(n,allc,CO); print('per pipe choices',[len([1 for k in live if k[0]==q]) for q in PQ],'pipes with both directions',sum(1 for q in PQ if {k[1] for k in live if k[0]==q}=={1,-1}),flush=True)
    for y in ty: h.changeColIntegrality(y,highspy.HighsVarType.kInteger)
    h.setOptionValue('mip_rel_gap',2e-5); h.setOptionValue('mip_feasibility_tolerance',1e-7); r=0
    while time.time()-t0<TL:
        h.setOptionValue('time_limit',h.getRunTime()+min(TL-(time.time()-t0),max(120.,TL/3))); h.run(); I=h.getInfo(); st=h.getModelStatus(); x=h.getSolution().col_value; ok=I.primal_solution_status==2; m=sep(x,1e-6) if ok else 0
        print('MIP round',r,st,'bound %.4f'%I.mip_dual_bound,'value %.4f'%I.objective_function_value,'nodes',I.mip_node_count,'new cuts',m,'gap to listed %.2e'%((U-I.mip_dual_bound)/U),'%.0fs'%(time.time()-t0),flush=True); r+=1
        if st==highspy.HighsModelStatus.kInfeasible or (st==highspy.HighsModelStatus.kOptimal and m==0): print('FINISHED',flush=True); break
