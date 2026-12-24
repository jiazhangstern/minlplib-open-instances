import sys,collections,re; from wno import *
nm=sys.argv[1]; P=read(nm); xs=[solx(P,z) for z in readsol(nm).values()]; X=min(xs,key=lambda x:objective(P,x)*(1 if P.sense=='min' else -1)) if xs else None
print('#####',nm,P.sense,objective(P,X) if X is not None else '','n',P.n,'m',P.m,'int',len(P.int)); og={P.vn[j]:round(float(c),6) for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)) if c}; print('obj',str(og)[:300],str(s(P.obj))[:200] if P.obj else '')
pat=collections.OrderedDict()
for k in range(P.m):
    e=str(s(P.con[k])) if P.con[k] else ''; key=(re.sub(r'[-\d.e]+','#',e)[:300],min(len(P.J[k]),6),P.cl[k]==P.cu[k]); pat.setdefault(key,[]).append(k)
for key,ks in list(sorted(pat.items(),key=lambda q:-len(q[1])))[:int(sys.argv[2])]:
    k=ks[0]; print(len(ks),'rows e.g.',k,str({P.vn[j]:round(float(c),6) for j,c in P.J[k].items() if c})[:170],'##',str(s(P.con[k]))[:200] if P.con[k] else '',P.cl[k],P.cu[k])
print('bounds',collections.Counter((P.lb[j],P.ub[j]) for j in range(P.n)).most_common(6))
