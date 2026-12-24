"""full compact printout of a model, listed point's value next to each variable"""
from nl import *
def s(e):
    o=e[0]
    if o=='n': return '%g'%e[1] if isinstance(e[1],(int,float)) else str(e[1])
    if o=='v': return 'x%d'%e[1]
    if o=='+': return '('+'+'.join(s(a) for a in e[1:])+')'
    if o=='neg': return '-'+s(e[1])
    if o in '-*/^': return '('+s(e[1])+o+s(e[2])+')'
    return o+'('+','.join(s(a) for a in e[1:])+')'
nm=sys.argv[1]; P=read(nm); w=int(sys.argv[2]) if len(sys.argv)>2 else 400
sol=readsol(nm); X=min((solx(P,q) for q in sol.values()),key=lambda x:objective(P,x)*(1 if P.sense=='min' else -1)) if sol else [0]*P.n
print(nm,'n',P.n,'m',P.m,P.sense,'ints',len(P.int),'listed',objective(P,X),'viol',violation(P,X)); print('obj',s(P.obj) if P.obj else '',P.g); I=set(P.int)
for k in range(P.m):
    print(P.cn[k],'%g<='%P.cl[k] if P.cl[k]>-1e30 and P.cl[k]!=P.cu[k] else '',(s(P.con[k]) if P.con[k] else '')[:w],' '.join('%+g*x%d'%(c,j) for j,c in P.J[k].items() if c)[:w],('=' if P.cl[k]==P.cu[k] else '<=')+'%g'%P.cu[k] if P.cu[k]<1e30 else '')
print(' '.join('x%d%s[%g,%g]=%.5g'%(j,'i' if j in I else '',P.lb[j],P.ub[j],X[j]) for j in range(P.n)))
