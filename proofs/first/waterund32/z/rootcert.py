"""python z/rootcert.py name : root bound of the tracer form from the model limits: interior point multipliers, then the bound computed in exact rational arithmetic (no solver value used)"""
import sys; from obcb import *; import chk; from fractions import Fraction as Fr
nm=sys.argv[1]; s=Oc(nm,{}); lo,hi=s.lo.copy(),s.hi.copy(); t0=time.time(); k=s.nr-1; keep=s.ru[k]; s.ru[k]=INF; o=s.ipm(lo,hi,s.c,tl=60.); s.ru[k]=keep; y=o[4]; i=np.nonzero(y)[0]; print(nm,s.st,'solver %.6f'%s.obj,'recomputed %.6f'%o[1],'multipliers',len(i),'%.0fs'%(time.time()-t0),flush=True)
f='runs/w2/root_%s.pkl'%nm; pickle.dump(dict(name=nm,fac=FAC,lim=s.lim,lo0=s.lo[s.bv],hi0=s.hi[s.bv],bv=s.bv,log=[(s.lo[s.bv],s.hi[s.bv],('inf',-1,0,0.,i,y[i]))]),open(f,'wb')); chk.setup(f)
# exact: put the cost row in with multiplier -1; the contradiction margin plus the limit is the exact bound
D=chk.D; l,u,e=D['log'][0]; I=np.r_[e[4],k]; Y=np.r_[e[5],-1.]; order=np.argsort(I); D['log'][0]=(l,u,('inf',-1,0,0.,I[order],Y[order])); r=chk.step(0); print('EXACT',nm,'bound %.8f'%(r[3]+s.lim),'row signs ok',r[2]!='sign','listed %.6f'%s.N.UB,'gap %.3e'%((s.N.UB-r[3]-s.lim)/(r[3]+s.lim)),'%.0fs'%(time.time()-t0))
