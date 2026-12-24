"""the listed designs (own hydraulics recomputed) must satisfy every row of the model, for the starting ranges and for the saved tightened ranges"""
import os; from wb2 import *; from scipy.optimize import brentq,fsolve
def sol(f):
    d={}
    for l in open(f):
        p_=l.split()
        if len(p_)>=2: d[p_[0]]=float(p_[1])
    return d
def point(M_,s_):
    z=np.zeros(M_.n); 
    for v in dem: z[M_.p[v]]=H0-s_[v]
    miss=0
    for q in PQ:
        C,A,i,j=pipe[q]; d=[b for b in area[A] if s_.get(b,0)>.5]; assert len(d)==1; Q=1000*s_.get(q,0.); sg=1 if Q>=0 else -1; key=(q,sg,d[0])
        if key not in M_.Y: miss+=1; print('   not in model',key,Q,M_.rg[q]); continue
        y,x,D,e,f,k,lo,hi=M_.Y[key]; Q=abs(Q); dr=sg*((H0 if i==src else s_[i])-(H0 if j==src else s_[j])); z[y]=1; z[x]=Q; z[D]=dr; z[e]=k*Q**(a+1)/(a+1); z[f]=a/(a+1)*k**(-1/a)*max(dr,0)**b1
    return z,miss
if __name__=='__main__':
    live={(q,sg,d) for q in PQ for sg in (1,-1) for d in area[pipe[q][1]]}; sets=[('start',flow0(),live)]
    if os.path.exists('runs/wb.pkl'): sets.append(('tightened',)+tuple(pickle.load(open('runs/wb.pkl','rb'))))
    for nm,rg,lv in sets:
        M_=Mod(rg,lv)
        for i in (1,2,3):
            s_=sol('data/minlplib/x_sol/minlplib/sol/waternd_blacksburg.p%d.sol'%i); c=sum(cost[b] for b in cost if s_.get(b,0)>.5); z,miss=point(M_,s_); lp=M_.h.getLp(); A_=lp.a_matrix_; act=np.zeros(lp.num_row_); st,ix,va=np.array(A_.start_),np.array(A_.index_),np.array(A_.value_)
            for r in range(lp.num_row_ if A_.format_==H.MatrixFormat.kRowwise else 0): act[r]=(va[st[r]:st[r+1]]*z[ix[st[r]:st[r+1]]]).sum()
            if A_.format_==H.MatrixFormat.kColwise:
                for c_ in range(lp.num_col_): np.add.at(act,ix[st[c_]:st[c_+1]],va[st[c_]:st[c_+1]]*z[c_])
            viol=np.maximum(np.array(lp.row_lower_)-act,act-np.array(lp.row_upper_)); o=np.argsort(-viol)[:3]; bv=max(np.maximum(np.array(lp.col_lower_)-z,z-np.array(lp.col_upper_)))
            print(nm,'design',i,'cost %.4f'%c,'choices missing',miss,'largest row violations',['%d:%.1e'%(r,viol[r]) for r in o],'bound violation %.1e'%bv,flush=True)
