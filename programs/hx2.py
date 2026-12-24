"""heatexch_gen2: process exchangers have area infimum 0 (pole); a utility exchanger's area cost depends on its duty Q only (its approach temperature is limited by a linear row in Q).
Piecewise-constant lower bounds of that cost on duty segments -> MILP lower bound; refined around the MILP solutions."""
import sys; sys.argv=[sys.argv[0],'heatexch_gen2']+sys.argv[1:]
from hxpt import *; import time,os; t0=time.time(); inf=highspy.kHighsInf; MG=float(os.environ.get('MG','0'))
if MG:
    for v in dts: P.lb[v]=max(P.lb[v],10.)+MG
co=1200.; C=lambda Q,L: co*(.01+Q/(.01+L))**.6
def base(rel):
    h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',2); h.setOptionValue('mip_rel_gap',1e-9); h.setOptionValue('primal_feasibility_tolerance',1e-9); h.setOptionValue('mip_feasibility_tolerance',1e-9)
    for j in range(P.n): h.addVar(max(P.lb[j],-inf),min(P.ub[j],inf)); h.changeColCost(j,P.g.get(j,0.)); (not rel and j in I) and h.changeColIntegrality(j,highspy.HighsVarType.kInteger)
    for k in lin: ix=[j for j,c in P.J[k].items() if c]; h.addRow(max(P.cl[k],-inf),min(P.cu[k],inf),len(ix),np.array(ix,dtype=np.int32),np.array([P.J[k][j] for j in ix],float))
    return h
R={}
dbg=1
h=base(True); [h.changeColCost(j,0.) for j in range(P.n)]
def ext(j,s,fix={}):
    for a,v in fix.items(): h.changeColBounds(a,v,v)
    h.changeColCost(j,-s); h.run(); ok=h.getModelStatus()==highspy.HighsModelStatus.kOptimal; r=s*-h.getInfo().objective_function_value*1. if False else h.getSolution().col_value[j]; h.changeColCost(j,0.)
    for a in fix: h.changeColBounds(a,max(P.lb[a],-inf),min(P.ub[a],inf))
    if not ok: print('LP status',h.modelStatusToString(h.getModelStatus()),j,s,fix)
    return r if ok else None
for k in util:
    v,p,Q,b=U[k]; qm=ext(Q,1); a1=ext(v,1,{Q:qm}); am=ext(v,1,{Q:qm*.95}); a0=a1-(a1-am)*20; at=ext(v,1,{Q:qm*.9}); assert abs(at-(a1-(a1-am)*2))<1e-6; R[k]=(Q,v,p,b,qm,a0,a1); print('utility row',P.cn[k],'Q x%d<=%.5g'%(Q,qm),'v x%d pole %.6g vmax at Q=0/half/full'%(v,p),a0,am,a1)
def Lm(k,v): x=[1.]*P.n; x[R[k][1]]=v; return F(k,x)
def vmax(k,q): Q,v,p,b,qm,a0,a1=R[k]; return a0+(a1-a0)*q/qm
def low(k,q1,q2):
    Q,v,p,b,qm,a0,a1=R[k]; w=max(vmax(k,q1),vmax(k,q2),10.)*(1+1e-9)
    if q2==0: return C(0.,1.)
    if w>=p*(1-1e-7) : return C(0.,1.)
    return C(q1,Lm(k,w))*(1-1e-9)
def true(k,q):
    Q,v,p,b,qm,a0,a1=R[k]; w=max(vmax(k,q),10.)
    return C(0.,1.) if q<1e-9 or w>p*(1+1e-7) else C(q,Lm(k,min(w,p*(1-1e-7))))
nA=sum(1 for j in range(105,126)); assert abs(ev(P.obj,[0.]*P.n,P)-nA*co*.01**.6)<1e-6; c0=co*.01**.6*(nA-len(util)); seg={k:[0.]+list(np.linspace(0,R[k][4],41)[1:]) for k in util}; best=(1e18,None)
for k in util:
    p=R[k][2]; a0,a1,qm=R[k][5],R[k][6],R[k][4]
    if (a0-p)*(a1-p)<0: q=qm*(p-a0)/(a1-a0); seg[k]=sorted(set(seg[k]+[q*(1+1e-6)]))
for it in range(40):
    h=base(False); nv=P.n; m={}
    for k in util:
        Q=R[k][0]; S=[(0.,0.)]+list(zip(seg[k][:-1],seg[k][1:])); z=[]
        for (a,b_) in S: h.addVar(0.,1.); h.changeColIntegrality(nv,highspy.HighsVarType.kInteger); h.changeColCost(nv,low(k,a,b_)); z.append(nv); nv+=1
        n=len(S); h.addRow(1.,1.,n,np.array(z,dtype=np.int32),np.ones(n)); h.addRow(0.,inf,n+1,np.array([Q]+z,dtype=np.int32),np.array([1.]+[-a for a,_ in S])); h.addRow(-inf,0.,n+1,np.array([Q]+z,dtype=np.int32),np.array([1.]+[-b_ for _,b_ in S])); m[k]=(S,z)
    h.writeModel('runs/op/hx2_final.mps') if it>=3 else None
    h.run(); x=np.array(h.getSolution().col_value); L=h.getInfo().mip_dual_bound+c0; lin_=sum(P.g.get(j,0.)*x[j] for j in range(P.n)); T=c0+lin_+sum(true(k,x[R[k][0]]) for k in util)
    if T<best[0]: best=(T,x[:P.n].copy())
    print('it',it,'lower bound %.6f'%L,'true cost there %.6f'%T,'best %.6f'%best[0],'gap %.2e'%((best[0]-L)/best[0]),'segments',sum(len(s) for s in seg.values()),'%.0fs'%(time.time()-t0),flush=True)
    if best[0]-L<1e-6*best[0]: break
    for k in util:
        S,z=m[k]; i=int(np.argmax([x[j] for j in z])); a,b_=S[i]; q=x[R[k][0]]
        if b_-a>1e-7: seg[k]=sorted(set(seg[k]+[a+(b_-a)*t for t in (.1,.25,.5,.75,.9)]+([q] if a<q<b_ else [])))
np.save('runs/op/hx2_best%s.npy'%('m' if MG else ''),best[1]); print({P.cn[k]:(best[1][R[k][0]],vmax(k,best[1][R[k][0]]),R[k][2]) for k in util})

print('constant c0 %.9f'%c0)
