"""Repairs end nodes that the check (vtree.py) could not prove: such a node is split further, and every part must pass the value of the check itself; the splits are put into the tree files in place of the closed node.
fixleaves.py OUTDIR STAGE GOAL [write]     OUTDIR/check_<STAGE>.jsonl: values found by vtree.py for the present tree files.  Afterwards the whole check has to be run again (or continued: see below).
With write: new tree files, the old ones are kept as tree_K.jsonl.before; the parts and their values go to OUTDIR/fixed.jsonl"""
import sys,os,json,time; av=sys.argv[:]; out,stage,goal=av[1],int(av[2]),float(av[3]); sys.argv=['x']; b=os.environ.get('INST','a5')
import numpy as np, vtree, tree_run
from vtree import read,Leaf,model,HERE
for k,x in enumerate(json.load(open(out+'/targets.json'))): vtree.TARGET[k+1]=x
def places(stage):
    """same replay as vtree.read: for every closed node its splits and its place (stage, line, position)"""
    front=[[]]; closed=[]; loc=[]; FR={}
    for k in range(1,stage+1):
        items=dict(enumerate(front)); nxt=len(items); FR[k]=[]
        for ln,line in enumerate(open(out+'/tree_%d.jsonl'%k)):
            i,o=json.loads(line); st=[items.pop(i)]
            for p,q in enumerate(o):
                c=st.pop()
                if q==0: closed.append(c); loc.append((k,ln,p))
                elif len(q)==2:
                    if q[0]==1 and q[1]<vtree.TARGET[k]: items[nxt]=c; nxt+=1
                    else: FR[k].append(c)
                else: l,kd,e,al=q; st.append(c+[(l,kd,e,al,-1)]); st.append(c+[(l,kd,e,al,1)])
        front=FR[k]
    return closed,front,loc
if __name__=='__main__':
    t0=time.time(); closed,front,loc=places(stage); L=closed+front; n=len(L); o=sorted(range(n),key=lambda k:L[k]); V=np.full(n,np.nan)
    for q in open(out+'/check_%d.jsonl'%stage):
        try: k,v,e,h=json.loads(q)
        except ValueError: continue
        if h==n: V[k:k+len(v)]=v
    bad=[o[k] for k in np.where(V<goal)[0]]; print('end nodes',n,'checked',int(np.isfinite(V).sum()),'below',goal,':',len(bad),'%.0fs'%(time.time()-t0),flush=True); assert all(j<len(closed) for j in bad)
    tree_run.init(b,float(os.environ['CUT'])); W=tree_run.W; W.CUT=goal+40.; W.H.setOptionValue('objective_bound',W.CUT); W.KE=.35; W.ep=.5          # a far cutoff: the solver may not close anything by itself, it only proposes splits
    vtree.init(b); F=vtree.LF; new={}; 
    for j in bad:
        tr=[]; res=[]; st=[closed[j]]; t1=time.time(); first=None
        while st:
            c=st.pop(); v=F.value(c,goal+.06)[0]; first=v if first is None else first
            if v>=goal: tr.append(0); res.append(v); continue
            W.cutdown(W.m0); W.add(c); W.setb(W.B0); W.epv=None; w=W.run(); x=np.array(W.H.getSolution().col_value); r=W.branch(w,c,W.getb(),x) if w<1e29 else None
            if r is None: print('  no split found',v,w,flush=True); break
            z=r[0]; sp=(z[1],z[2],z[3],float(z[4])); tr.append(sp); st.append(c+[sp+(-1,)]); st.append(c+[sp+(1,)]); assert len(tr)<2000
        else: new[j]=(tr,res)
        print('node',j,'place',loc[j],'splits',len(closed[j]),'value %.4f'%first,'solver %.4f'%(w if len(tr)>1 else first),'parts',len(res),'smallest %.4f'%min(res+[9e9]),'%.1fs'%(time.time()-t1),flush=True)
    print('repaired',len(new),'of',len(bad),'smallest part %.4f'%min([min(q[1]) for q in new.values()]+[9e9]))
    if 'write' in av and len(new)==len(bad):
        by={}
        for j,(tr,res) in new.items(): k,ln,p=loc[j]; by.setdefault(k,{}).setdefault(ln,[]).append((p,tr))
        for k,d in by.items():
            f=out+'/tree_%d.jsonl'%k; g=open(f+'.new','w')
            for ln,line in enumerate(open(f)):
                if ln in d:
                    i,q=json.loads(line)
                    for p,tr in sorted(d[ln],reverse=True): assert q[p]==0; q[p:p+1]=tr
                    line=json.dumps([i,q])+'\n'
                g.write(line)
            g.close(); os.replace(f,f+'.before') if not os.path.exists(f+'.before') else None; os.replace(f+'.new',f); print('written',f,len(d),'lines changed')
        with open(out+'/fixed.jsonl','a') as g:
            for j,(tr,res) in new.items(): g.write(json.dumps([closed[j],tr,res])+'\n')
