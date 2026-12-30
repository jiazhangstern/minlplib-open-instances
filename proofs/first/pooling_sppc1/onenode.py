"""the end nodes that stayed below the goal in the run with seed 77, computed again alone: other seeds, more rounds; every value is a proved one"""
import sys,os,lzma,json; sys.path.insert(0,os.getcwd())
import vcut; from vcut import *
out,stage='r',5; TG=json.load(open(out+'/targets.json'))
for k,x in enumerate(TG): TARGET[k+1]=x
vtree.TARGET.update(TARGET); goal=TG[stage-1]; vcut.INST='c1'; front,closed,cnt=read(out,stage); L=sorted(closed+front); V=np.load(out+'/cut_values_5_s77.npy'); assert len(V)==len(L)
def rd(f): 
    v=np.full(len(L),np.nan)
    for l in lzma.open(f,'rt'):
        if l.strip(): q=json.loads(l); a=q[1]; v[q[0]:q[0]+len(a)]=np.fmax(v[q[0]:q[0]+len(a)],a)
    return v
H=store(os.environ['CUTS']).hints(L); F=vcut.init('c1'); J=np.where(V<goal)[0]; print('seed',os.environ.get('SEED','7'),'below the goal with seed 77:',J.tolist(),V[J].tolist(),'| goal',goal)
for f in('values/cut_check_5.jsonl.xz','values/cut_check_5_s11.jsonl.xz'): print(f,'same nodes:',rd(f)[J].tolist())
for j in J:
    c=L[j]; print('splits',len(c),'stored cuts',len(H.get(tuple(c),[])))
    for kw in(dict(),dict(rounds=120,newmax=40)): v,e=F.value(c,goal,G=H.get(tuple(c),[]),**kw); print(kw,'proved value %.4f rounding %.1e new cuts %d not proved %d'%(v,e,F.nnew,F.nbad),flush=True)
