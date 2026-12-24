from nl import *
def s(e):
    o=e[0]
    if o=='n': return e[1]
    if o=='v': return 'x%d'%e[1]
    if o=='+': return '('+' + '.join(s(a) for a in e[1:])+')'
    if o in '-*/^': return '('+s(e[1])+o+s(e[2])+')'
    return o+'('+','.join(s(a) for a in e[1:])+')'
def show(n,mc=8,w=300):
    P=read(n); print('=====',n,'n',P.n,'m',P.m,P.sense,'ints',len(P.int)); print('obj',(s(P.obj) if P.obj else '')[:w],dict(list(P.g.items())[:8]))
    ks=list(range(P.m)); ks=ks if P.m<=mc else ks[:mc//2]+ks[P.m//2:P.m//2+mc//4]+ks[-(mc//4):]
    for k in ks: print(' ',k,P.cn[k],P.cl[k],'<=',(s(P.con[k]) if P.con[k] else '')[:w],dict(list(P.J[k].items())[:7]),'<=',P.cu[k])
    b={}; 
    for j in range(P.n): b[(P.lb[j],P.ub[j],j in set(P.int))]=b.get((P.lb[j],P.ub[j],j in set(P.int)),0)+1
    print('  bounds',list(b.items())[:8])
if __name__=='__main__':
    for n in sys.argv[1:]: show(n)
