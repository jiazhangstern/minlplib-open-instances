import sys,re,collections
nm=sys.argv[1]; N=int(sys.argv[2]) if len(sys.argv)>2 else 12
from nl import *
P=read(nm)
def s(e):
    o=e[0]
    if o=='n': return '%.4g'%float(e[1])
    if o=='v': return 'x%d'%e[1]
    if o=='+': return '('+'+'.join(s(a) for a in e[1:])+')'
    if o=='neg': return '-'+s(e[1])
    if o in '-*/^': return '('+s(e[1])+o+s(e[2])+')'
    return o+'('+','.join(s(a) for a in e[1:])+')'
shape=collections.OrderedDict()
for k in range(P.m):
    t=s(P.con[k]) if P.con[k] else ''; t2=re.sub(r'x\d+','x',re.sub(r'(?<![x\d])-?\d*\.?\d+(e[-+]?\d+)?','n',t)); sg='=' if P.cl[k]==P.cu[k] else '<' if P.cu[k]<1e29 else '>'; key=(t2[:300],sg,len([c for c in P.J[k].values() if c])); shape.setdefault(key,[]).append(k)
I=set(P.int); print('n',P.n,'m',P.m,P.sense,'ints',len(I),'obj',(s(P.obj) if P.obj else '')[:300],'lin',dict(list(P.g.items())[:12]))
print('bounds',collections.Counter((round(P.lb[j],5),round(P.ub[j],5),j in I) for j in range(P.n)).most_common(8)); print('shapes',len(shape))
for key,v in list(shape.items())[:N]:
    k=v[0]; print(' ',len(v),'x',P.cn[k],(s(P.con[k]) if P.con[k] else '')[:230],{j:round(c,5) for j,c in list(P.J[k].items())[:7] if c},P.cl[k],P.cu[k])
