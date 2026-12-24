import sys,pickle; import pf2,clarabel; from tsobbt import *
nm='transswitch0118p'; setup(nm,'sdp')
def L(f): J=json.load(open(f)); return dict(lo=dict(J['lo']),hi=dict(J['hi']),th={tuple(a):t for a,t in J['th']},z={int(a):v for a,v in J['z']})
B=L('runs/tsobbt_transswitch0118p.json'); H,pc,cnt,done,fixed=pickle.load(open('runs/tsbb_transswitch0118p.pkl','rb')); H=sorted(H,key=lambda h:h[0])
import numpy as np
for h in (H[0],H[5],H[len(H)//2],H[-3]):
    k=model(B,fx=h[2]); lo,hi=tighten(k); bad=lo>hi; m=(lo+hi)/2; lo[bad]=m[bad]-1e-8; hi[bad]=m[bad]+1e-8
    t=time.time(); st,val,y,lam,Zs,xs=relax2(k,lo,hi,tl=120); t=time.time()-t; parts={}; lb=check2(k,lo,hi,y,lam,Zs,parts=parts); 
    w=sorted(((p[1]-min(0,0),v,p[0],lo[v],hi[v]) for v,p in parts.items()),key=lambda q:-abs(q[2])*(q[4]-q[3]))[:5]
    print('depth',len(h[2]),'fixed vars',int((lo==hi).sum()),st,'%.1fs'%t,'solver value %.4f checked %.4f'%(val,lb),'cones',len(k.cones),'psd',len(k.psd),max(d for d,_ in k.psd),'rows',len(k.L)); print('   largest residual*width',[('%d'%v,'%.2e'%r,'%.3g'%l,'%.3g'%u) for _,v,r,l,u in w],flush=True)
