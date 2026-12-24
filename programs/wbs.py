"""waternd_blacksburg rescaled for SCIP: flows in L/s, head drop split per diameter (D_d nonzero only for the chosen diameter): signpower(Q,1.852)=sum_d D_d/K_d.  usage: wbs.py cutoff seconds seed"""
import sys,os; from wb2 import *; from wbchk import sol; from pyscipopt import Model
cut,tl,seed=float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]); rg=flow0(); L=['STATISTICS','  Problem name     : wb','OBJECTIVE','  Sense            : minimize','VARIABLES']; C_=[]; f=lambda v:repr(float(v))
for v in dem: L.append('  [continuous] <%s>: obj=0, original bounds=[%s,%s]'%(v,f(B[v]['lo']),f(B[v]['up'])))
L.append('  [continuous] <%s>: obj=0, original bounds=[%s,%s]'%(src,f(H0),f(H0)))
for q in PQ:
    C,A,i,j=pipe[q]; ds=sorted(area[A],key=lambda b:area[A][b]); l,v=rg[q]; up=H0-B[j]['lo'] if j!=src else 0.; dn=H0-B[i]['lo'] if i!=src else 0.; L.append('  [continuous] <Q%s>: obj=0, original bounds=[%s,%s]'%(q,f(l),f(v)))
    for d in ds:
        L.append('  [binary] <%s>: obj=%s, original bounds=[0,1]'%(d,f(cost[d]))); L.append('  [continuous] <D%s>: obj=0, original bounds=[%s,%s]'%(d,f(-dn),f(up)))
        k=K(q,d); m=2000*area[A][d]; hp=min(up,k*m**a); hn=min(dn,k*m**a); C_+=['  [linear] <u%s>: <D%s>[C] -%s<%s>[B] <= 0;'%(d,d,f(hp),d),'  [linear] <l%s>: <D%s>[C] +%s<%s>[B] >= 0;'%(d,d,f(hn),d)]
    C_.append('  [linear] <one%s>: '%q+' '.join('+1<%s>[B]'%d for d in ds)+' == 1;'); C_.append('  [linear] <head%s>: <%s>[C] -1<%s>[C] '%(q,i,j)+' '.join('-1<D%s>[C]'%d for d in ds)+' == 0;')
    for sg in '+-': C_.append('  [linear] <vel%s%s>: %s1<Q%s>[C] '%(q,'p' if sg=='+' else 'n',sg,q)+' '.join('-%s<%s>[B]'%(f(2000*area[A][d]),d) for d in ds)+' <= 0;')
    C_.append('  [nonlinear] <flow%s>: signpower(<Q%s>[C],1.852) '%(q,q)+' '.join('-%s*<D%s>[C]'%(f(1/K(q,d)),d) for d in ds)+' == 0;')
for v in dem: C_.append('  [linear] <bal%s>: '%v+' '.join('%s1<Q%s>[C]'%('-' if c>0 else '+',q) for q,c in inc[v].items())+' == %s;'%f(dem[v]))
fn='runs/wbs_%d.cip'%os.getpid(); open(fn,'w').write('\n'.join(L+['CONSTRAINTS']+C_+['END',''])); m=Model(); m.readProblem(fn); os.remove(fn)
if tl==0:       # check: which listed designs satisfy this model (small tolerance)
    for i in (1,2,3):
        s_=sol('data/minlplib/x_sol/minlplib/sol/waternd_blacksburg.p%d.sol'%i); S=m.createSol(); 
        for v in m.getVars():
            n_=v.name; 
            if n_[0]=='x': z=s_.get(n_,H0)
            elif n_[0]=='b': z=round(s_.get(n_,0))
            elif n_[0]=='Q': z=1000*s_.get(n_[1:],0.)
            else: q=[p_ for p_ in PQ if n_[1:] in area[pipe[p_][1]]][0]; C,A,u,w=pipe[q]; z=(s_.get(u,H0)-s_.get(w,H0)) if s_.get(n_[1:],0)>.5 else 0.
            m.setSolVal(S,v,z)
        print('design',i,'objective',m.getSolObjVal(S),'accepted',m.checkSol(S,printreason=False)); 
    sys.exit()
if cut: m.setObjlimit(cut)
m.setParam('limits/time',tl); m.setParam('randomization/randomseedshift',seed); m.setParam('numerics/feastol',1e-7); m.setParam('display/freq',5000); m.optimize(); 
if m.getNSols():
    import json; g={v.name:m.getVal(v) for v in m.getVars(transformed=False)}; json.dump(g,open('runs/wbs_sol_%s.json'%seed,'w'))
print('RESULT',m.getStatus(),'bound',m.getDualbound(),'cutoff',cut,'nodes',m.getNNodes(),'solutions',m.getNSols(),flush=True)
