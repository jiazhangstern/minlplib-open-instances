"""chp_shorttermplan1b: rows  c*y <= q(x)*on  with x<=U*on, L*on<=x: for concave q the perspective  c*y <= on*q(x/on)  is valid and convex; tangent planes: q(s)on+q'(s)(x-s on).  Convex q: chord on [L,U].  usage: chp.py name seconds threads"""
import sys,time; from wno import *; import highspy
nm=sys.argv[1]; TL=float(sys.argv[2]); th=int(sys.argv[3]); P=read(nm); X=np.array(min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x) if violation(P,x)<1e-5 else 9e9),float); UB=objective(P,X); I=set(P.int)
def poly(t,j):
    """coefficients (c0,c1,c2) of a quadratic in x_j, or None"""
    o=t[0]
    if o=='n': return np.array([float(t[1]),0,0])
    if o=='v': return np.array([0,1.,0]) if t[1]==j else None
    a=[poly(b,j) for b in t[1:]]
    if any(q is None for q in a): return None
    if o=='+': return sum(a)
    if o=='-': return a[0]-a[1]
    if o=='neg': return -a[0]
    if o=='*':
        r=a[0]
        for b in a[1:]: r=np.convolve(r,b); assert np.abs(r[3:]).max(initial=0)<1e-300; r=r[:3]
        return r
    if o=='^' and t[2][0]=='n' and float(t[2][1])==2: r=np.convolve(a[0],a[0]); assert abs(r[3:]).max()<1e-300; return r[:3]
    return None
nlr=[k for k in range(P.m) if P.con[k] and P.con[k][0]!='n']; rel=[]; other=[]; lo={}
for k in range(P.m):       # semicontinuous limits: x<=U on, x>=L on
    J=[(j,float(c)) for j,c in P.J[k].items() if c]
    if len(J)==2 and k not in nlr and P.cu[k]==0:
        (a,ca_),(b,cb)=J
        if b in I: (a,ca_),(b,cb)=(b,cb),(a,ca_)
        if a in I and b not in I: 
            if cb<0: lo.setdefault((b,a),[None,None]); q=lo[b,a]; q[0]=max(q[0] or -1e9,ca_/-cb)
            else: lo.setdefault((b,a),[None,None]); q=lo[b,a]; q[1]=min(q[1] if q[1] is not None else 1e9,-ca_/cb)
for k in nlr:
    vs=rowvars(P,k); on=[j for j in vs if j in I]; e=P.con[k]; ok=False
    sg_=1.
    if e[0]=='*': e=('neg',e); sg_=-1.
    if len(on)==1 and e[0]=='neg' and e[1][0]=='*' and e[1][-1]==('v',on[0]) and len(e[1])==3 and P.cu[k]==0:
        lin=[(j,float(c)) for j,c in P.J[k].items() if c]; x=[j for j in vs if j!=on[0] and j not in dict(lin)]
        if len(lin)==1 and len(x)==1:
            q=poly(e[1][1],x[0]); q=None if q is None else sg_*np.array(q)
            if q is not None and (x[0],on[0]) in lo and None not in lo[x[0],on[0]]: rel.append((k,on[0],x[0],lin[0][0],lin[0][1],q,*lo[x[0],on[0]])); ok=True
    if not ok: other.append(k)
print(nm,'nonlinear rows',len(nlr),'perspective rows',len(rel),'dropped (relaxed)',len(other),'concave',sum(r[5][2]<0 for r in rel),'load limits',sorted({(round(r[6],2),round(r[7],2)) for r in rel}),'listed',UB)
pt={}
import re
for k in other: pt.setdefault(re.sub(r'[-\d.e]+','#',str(s(P.con[k]))),[]).append(k)
for p_,ks in list(pt.items())[:8]: print('  dropped form',len(ks),ks[0],{j:round(float(c),4) for j,c in P.J[ks[0]].items() if c},str(s(P.con[ks[0]]))[:140],P.cl[ks[0]],P.cu[ks[0]])
# dropped rows must be implied when on=1 or be big-M copies
for k in other[:0]: print(k,str(s(P.con[k])))
h=highspy.Highs(); h.setOptionValue('output_flag',True); h.setOptionValue('log_file',''); og=dict(P.g.items() if isinstance(P.g,dict) else enumerate(P.g)); inf=highspy.kHighsInf
for j in range(P.n): h.addVar(max(P.lb[j],-inf),min(P.ub[j],inf)); h.changeColCost(j,float(og.get(j,0) or 0)); 
for j in I: h.changeColIntegrality(j,highspy.HighsVarType.kInteger)
for k in range(P.m):
    if k in nlr: continue
    J=[(j,float(c)) for j,c in P.J[k].items() if c]; h.addRow(P.cl[k] if P.cl[k]>-1e19 else -inf,P.cu[k] if P.cu[k]<1e19 else inf,len(J),np.array([j for j,_ in J],dtype=np.int32),np.array([c for _,c in J]))
def cut(r,s_):
    k,on,x,y,c,q,L_,U_=r; v=q[0]+q[1]*s_+q[2]*s_*s_; d=q[1]+2*q[2]*s_; h.addRow(-inf,0.,3,np.array([y,x,on],dtype=np.int32),np.array([c,-d,-(v-d*s_)]))
for r in rel:
    k,on,x,y,c,q,L_,U_=r
    if q[2]<=0: [cut(r,s_) for s_ in np.linspace(L_,U_,9)]
    else: f_=lambda s_:q[0]+q[1]*s_+q[2]*s_*s_; d=(f_(U_)-f_(L_))/(U_-L_); h.addRow(-inf,0.,3,np.array([y,x,on],dtype=np.int32),np.array([c,-d,-(f_(L_)-d*L_)]))
t0=time.time(); ints=sorted(I)
def sep(sol):
    n=0
    for r in rel:
        k,on,x,y,c,q,L_,U_=r
        if q[2]<0 and sol[on]>1e-6:
            s_=min(max(sol[x]/sol[on],L_),U_)
            if c*sol[y]-sol[on]*(q[0]+q[1]*s_+q[2]*s_*s_)>1e-6: cut(r,s_); n+=1
    return n
h.setOptionValue('output_flag',False); h.setOptionValue('threads',th)
for j in ints: h.changeColIntegrality(j,highspy.HighsVarType.kContinuous)
for it in range(40):
    h.run(); v=h.getInfo().objective_function_value; n=sep(np.array(h.getSolution().col_value)); 
    if it%5==0 or n==0: print('  LP round',it,'bound',v,'cuts',n,'%.0fs'%(time.time()-t0),flush=True)
    if n==0: break
for j in ints: h.changeColIntegrality(j,highspy.HighsVarType.kInteger)
h.setOptionValue('mip_rel_gap',2e-5); 
for it in range(20):
    left=TL-(time.time()-t0)
    if left<5: break
    h.setOptionValue('time_limit',h.getRunTime()+left if hasattr(h,'getRunTime') else left); h.run(); i=h.getInfo(); sol=np.array(h.getSolution().col_value); n=sep(sol) if len(sol) else 0; print('MIP round',it,h.getModelStatus(),'bound',i.mip_dual_bound,'value',i.objective_function_value,'nodes',i.mip_node_count,'new cuts',n,'violation in the true model',violation(P,sol) if len(sol) else None,'rel gap to listed %.2e'%((UB-i.mip_dual_bound)/abs(UB)),'%.0fs'%(time.time()-t0),flush=True); np.save('runs/%s_sol.npy'%nm,sol)
    if n==0 or (UB-i.mip_dual_bound)/abs(UB)<5e-5 or 'Time' in str(h.getModelStatus()): break
