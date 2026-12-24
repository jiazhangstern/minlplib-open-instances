"""blendgap: two lines. Line A empties sources 1,2,3 in order, line B sources 4,5,6 in order; each batch takes at most one source from each line.  So the source pairs in use follow one of 6 staircase paths; for each path the batch revenue is priced exactly on 1-D blends."""
import re,itertools,json; from blend import *
t=open('data/minlplib/x_gms/blendgap.gms').read(); i=t.index(';',t.index('Variables')); parts=re.split(r'\n\s*\n?e(\d+)\.\.',t[i:t.index('* set')]); E={int(parts[i]):re.sub(r'\s+','',parts[i+1]) for i in range(1,len(parts)-1,2)}
X=lambda c,j:'x%d'%(1+11*c+j); B=lambda c,j:'b%d'%(67+11*c+j); allr=set(E.values()); need=[]
for c in range(6): need.append('+'.join(X(c,j) for j in range(11))+'=L=800;')
for j in range(11):
    need+=[B(0,j)+'+'+B(1,j)+'+'+B(2,j)+'=L=1;',B(3,j)+'+'+B(4,j)+'+'+B(5,j)+'=L=1;',''.join('-'+X(c,j) for c in range(6))+'+x%d=E=0;'%(133+j),'x%d*x%d'%(145+j,133+j)+''.join('-%s*%s'%(q[c],X(c,j)) for c in range(6))+'=E=0;','sqr(x%d)*sqr(x%d)-('%(156+j,133+j)+'+'.join('sqr(%s)'%X(c,j) for c in range(6))+')=E=0;']
    for c in range(6): need.append('-%s+1000*%s=G=0;'%(X(c,j),B(c,j)))
    for l in range(3): need+=['x%d*x%d+x%d=E=%d;'%(167+3*j+l,156+j,145+j,13+l),'-errorf(x%d)+x%d=E=0;'%(167+3*j+l,200+3*j+l),'x%d+x%d=E=1;'%(200+3*j+l,233+3*j+l)]
    for a,b in ((0,1),(0,2),(1,2),(3,4),(3,5),(4,5)):        # source b may run only after source a is used up
        need.append(('+'.join(X(a,i) for i in range(j)) if j else '')+'-800*%s=G=0;'%B(b,j))
miss=[r for r in need if r not in allr]; print('rows used by the argument',len(need),'missing in the model file',len(miss),miss[:4])
obj='-('+'+'.join('(4-0.2*x%d+0.3*x%d)*x%d'%(201+3*j,235+3*j,133+j) for j in range(11))+')'; print('objective row has the expected form',E[360].startswith(obj) and E[360].endswith('-objvar=E=0;') and re.fullmatch(r'(\+0\.01\*b\d+){66}-objvar=E=0;',E[360][len(obj):]) is not None)
N=400000; lam=(np.arange(N)+.5)/N; G={}; tail={}
for a in range(3):
    for b in range(3,6):
        P=np.zeros((N,6)); P[:,a]=lam; P[:,b]=1-lam; G[a,b]=g(P)
# |d g/d lam| bound: phi<=0.3989; |dm|=|qa-qb|<=3.1, s>=1/sqrt2, |ds|<=1, |t-m|/s<=2.3*sqrt2 -> slope <= 0.5*0.3989*(3.1*1.4143+3.3*1.4143)
LIP=.5*.39895*(3.1*1.41422+3.3*1.41422); eps=LIP*.5/N
res=[]
for path in itertools.combinations(range(4),2):
    a,b=0,3; cells=[(a,b)]
    for st in range(4):
        if st in path: a+=1
        else: b+=1
        cells.append((a,b))
    # LP over prices: min 800 sum pi s.t. pi_a lam+pi_b(1-lam)>=g ; solved by cutting planes on the fine grid
    pi=np.full(6,4.3); rows=[]; rhs=[]
    for c in range(6): e=np.zeros(6); e[c]=1; rows.append(e); rhs.append(float(g(e)[0]))
    for it in range(200):
        r=linprog(np.full(6,800.),A_ub=-np.array(rows),b_ub=-np.array(rhs),bounds=[(0,10)]*6,method='highs'); pi=r.x; mx=0
        for a,b in cells:
            v=G[a,b]-pi[a]*lam-pi[b]*(1-lam); k=int(v.argmax())
            if v[k]>1e-9: e=np.zeros(6); e[a]=lam[k]; e[b]=1-lam[k]; rows.append(e); rhs.append(G[a,b][k])
            mx=max(mx,v[k])
        if mx<1e-9: break
    viol=max(float((G[a,b]-pi[a]*lam-pi[b]*(1-lam)).max()) for a,b in cells); viol=max(viol,max(float(g(np.eye(6)[c])[0]-pi[c]) for c in range(6)),0); ub=800*pi.sum()+4800*(viol+eps); res.append((ub,cells)); print([(a+1,b+1) for a,b in cells],'revenue <= %.5f'%ub,'it',it)
print('objective >=',-max(r[0] for r in res)+.06,'best listed -19134.61029','rel gap %.2e'%((max(r[0] for r in res)-.06-19134.61029)/19134.61))
