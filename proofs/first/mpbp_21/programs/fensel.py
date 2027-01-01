"""small selection of the inequalities: those with a multiplier at the optimum of the small linear program for every T and the contexts 'transfer out of tank 5 / 6 in period t'.  python work/fensel.py NN IN OUT"""
import sys,collections; sys.path[:0]=['work','.']
from fenchel import *
n,fi,fo=sys.argv[1:4]; cm=CM('mpbp_'+n); L=load(fi); use=collections.Counter(); m0=None
def bound(sel,T,ctx):
    m=esc30.model(cm,'0',['T:%d:%d'%(T,T)])
    for b,t in ctx: m.row([(m.z[i],1) for i in m.OUT[b,t]],1,inf); m.u[m.y[b,t]]=0.
    n0=len(m.rl)
    for q in sel: b=q['b']; m.row([((m.y[b,k] if a=='y' else m.inv[b,k] if a=='I' else m.f[k] if a=='f' else m.z[k]),c) for a,k,c in q['c']],-inf,q['r'])
    h=m.model(True); h.setOptionValue('output_flag',False); h.run(); return h.getInfo().objective_function_value,np.array(h.getSolution().row_dual)[n0:]
CT=[()]+[((5,t),) for t in range(1,5)]+[((6,t),) for t in range(1,5)]
TR=range(41,54) if n=='30' else range(54,74); T4=(42,44,46,48,50) if n=='30' else (56,60,64,68,72)
if n!='30': CT=[()]+[((b,t),) for b in (4,5,6,7,8) for t in (1,2,3)]
for T in TR:
    for c in CT if T in T4[:4] else CT[:1]:
        v,d=bound(L,T,c)
        for k,u in enumerate(d):
            if abs(u)>1e-6: use[k]+=1
for N in (60,120,len(use)):
    sel=[L[k] for k,_ in use.most_common(N)]; print(N,[(T,round(bound([],T,())[0],1),round(bound(sel,T,())[0],1),round(bound(L,T,())[0],1)) for T in T4],flush=True)
    open(fo%N if '%' in fo else fo,'w').write(''.join(json.dumps(q)+'\n' for q in sel))
