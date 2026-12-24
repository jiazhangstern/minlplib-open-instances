"""telecomsp: path file -> model point"""
import sys,pickle,os; sys.path[:0]=['work','.']
from show import *; import numpy as np
P=read('telecomsp_nor_sun'); xy,lk,T,H,src,dst=pickle.load(open('work/telmap.pkl','rb')); K=156; L=[[int(a) for a in l.split()] for l in open(sys.argv[1])]; x=[0.]*P.n; D=[int(l.split()[2])//2 for l in open('work/tel.txt').read().split('\n')[103:103+K]]
W=np.zeros(102); R=np.zeros((102,51)); 
for k in range(K):
    X,Y=L[2*k][1:],L[2*k+1][1:]
    for a in X: x[(a*K+k) if a<51 else 23970+(a-51)*K+k]=1.; W[a]+=D[k]
    for a in Y:
        x[7956+xy[a][0]*K+k]=1.
        for e in X:
            if e<51: R[a,e]+=D[k]
for a in range(102): x[xy[a][1]]=float(W[a]+R[a].max())
o,v=objective(P,x),violation(P,x); print('telecom',o,v)
if v<=1e-9:
    fn='work/sol/telecomsp_nor_sun.sol'; prev=1e99
    if os.path.exists(fn) if 'os' in globals() else False: prev=float(open(fn).readline().split()[1])
    if o<prev:
        with open(fn,'w') as h: h.write('objvar %.15g\n'%o+''.join('%s %.17g\n'%(P.vn[j],x[j]) for j in range(P.n) if x[j]))
