"""python mk32.py tag (env FAC) : start file for z/pw.py: one piece, the box of the model"""
import sys; sys.path.insert(0,'z'); from shv import *
nm,tag=sys.argv[1:3]; F=Oc(nm,{}); bv=F.bv; pickle.dump(dict(name=nm,fac=FAC,lim=F.lim,lo0=F.lo[bv],hi0=F.hi[bv],bv=bv,nodes={},todo=[('',F.lo[bv].copy(),F.hi[bv].copy(),None,None,-INF,[])],cur=None),open('runs/w2/pc_%s%s.pkl'%(nm,tag),'wb')); print(nm,'limit',F.lim)
