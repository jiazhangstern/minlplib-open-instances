"""data of a nuclear instance in physical form, and the best stored point: G, w, f, a, T, fresh count, K(t), p(t), chains"""
from nuclear import *
from wno import solx,readsol,objective,violation
import json,glob,os
def data(nm):
    A=analyse(nm,False); P=A['P']; last=A['last']; n=len(last); ix=A['ix']; steps=A['steps']; T=len(steps)
    a={round(-c,12) for _,t,nz in A['burn'] for c,v in t if len(v)==2}|{round(float(abs(c)),12) for _,t,nz in A['burn'] for c,v in t if len(v)==2}
    return A,n,T,a
if __name__=='__main__':
    for nm in sys.argv[1:]:
        A,n,T,a=data(nm); P=A['P']; G=A['G']; w=[float(A['w'][r]) for r in A['last']]
        print(nm,'n',n,'T',T,'a',[float(v) for v in a],'f',A['f'],'1/f',1/A['f'],'w',sorted(set(w)),'colsum',np.round(np.array(w)@G/np.array(w),4).tolist()); D=np.abs(np.array(w)[:,None]*G-(np.array(w)[:,None]*G).T).max(); print('  asymmetry of W G',D,'nonzeros per row',(G>0).sum(1).tolist(),'rho',float(A['rho']))
