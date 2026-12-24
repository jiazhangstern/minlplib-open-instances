import json,glob,os,math; from common import table; T=table().set_index('name'); L=[]
for f in glob.glob('runs/scip/*.base.json'):
    r=json.load(open(f)); n=os.path.basename(f)[:-10]
    if n not in T.index: continue
    p=T.primalbound[n]; v=r.get('primal',r.get('pb')); 
    if v is None or abs(v)>1e19: continue
    mn=T.objsense[n]=='min'; 
    if p!=p: L.append((9e9,n,p,v,r.get('viol')))
    else:
        g=(p-v if mn else v-p)/max(1e-9,abs(p))
        if g>1e-7: L.append((g,n,p,v,r.get('viol')))
L.sort(reverse=True); print(len(L)); [print('%-28s listed %.10g scip %.10g rel gain %.2e'%(n,p,v,g)) for g,n,p,v,_ in L]
r=json.load(open('runs/scip/btest14.base.json')); print({k:(v if not isinstance(v,(list,dict)) else '..%d'%len(v)) for k,v in r.items()})
