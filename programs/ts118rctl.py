import os; os.environ['FINE']='1'; os.environ['SHIFT']='2e-4'
from tsobbt2_ctl import *; from pf2 import canon
nm='transswitch0118r'; setup(nm,'sdp'); K=G['K']; P=G['P']; X=np.load('runs/transswitch0118r_x.npy'); J=json.load(open('runs/tsobbt2ctl_%s.json'%nm)); lo,hi,z,on=dict(J['lo']),dict(J['hi']),{int(a):v for a,v in J['z']},{int(a):t for a,t in J['on']}
print('cost',objective(P,X),'viol',violation(P,X),'target above cost',G['T']); B=sorted(canon(P).bus); e={k:(X[s[0]],X[s[1]]) for k,s in enumerate(B)}; assert set(e)==set(K.bus)
W={k:a*a+b*b for k,(a,b) in e.items()}; m=min(min(W[k]-lo[k],hi[k]-W[k]) for k in W); print('smallest room of a squared voltage inside its range %.2e'%m)
Z={s:int(round(X[s])) for s in K.sw}; print('settled switches',len(z),'disagreeing',[s for s in z if Z[s]!=z[s]],'lines off in the known design',sum(1-v for v in Z.values()))
for sg in (1,-1):
    room=[]
    for s,(a,b) in on.items():
        if Z[s]!=1: continue
        p,q=K.sw[s][0]; (e1,f1),(e2,f2)=e[p],e[q]; t=sg*math.atan2(e1*f2-e2*f1,e1*e2+f1*f2); room.append(min(t-a,b-t))
    print('angle sign',sg,'lines on',len(room),'outside',sum(r<0 for r in room),'smallest room %.4f'%min(room))
S=dict(lo=lo,hi=hi,th={tuple(a):t for a,t in J['th']},z=z,on=on); print('bound with the known switches and the control ranges',solve(model(S,fx=tuple(Z.items())))[1],'<= cost')
# and with the real ranges: the known design is above the target, so its box must end above the target or stay below its cost
