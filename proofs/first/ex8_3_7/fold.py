import pickle,sys,numpy as np
D=int(sys.argv[1]); S=pickle.load(open('runs/bb5_7.pkl','rb')); dep=lambda k:len(k.split('.')[1]) if '.' in k else 0; A={}
def boxof(key):
    r,p=key.split('.'); l=np.array([int(c)*.75 for c in r[1:]]);h=l+.75; k=r
    for q in p: j,m=S['split'][k][:2]; (h if q=='0' else l)[j]=m; k=k+('' if '.' in k else '.')+q
    return l,h
for z in S['todo']:
    if dep(z[0])>D: r,p=z[0].split('.'); A[r+'.'+p[:D]]=1
A={k:boxof(k) for k in A}; n=len(S['done']); f=lambda k:not any(k.startswith(a) for a in A)
for d in ('done','split'): S[d]={k:v for k,v in S[d].items() if f(k)}
S['todo']=[z for z in S['todo'] if f(z[0])]+[(k,*b) for k,b in A.items()]; print('folded',len(A),'closed',n,'->',len(S['done']),'todo',len(S['todo'])); pickle.dump(S,open('runs/bb5_7.pkl','wb'))
