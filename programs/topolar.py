"""convert a rectangular-voltage point of transswitchNNNN*r to the polar model *p and check it. args: NNNN(bus count) namer namep pkl out.pkl"""
import sys; from nl import *; import pickle
NB=int(sys.argv[1]); R=read(sys.argv[2]); P=read(sys.argv[3]); o,x=pickle.load(open(sys.argv[4],'rb'))[:2]; x=np.array(x,float)
def vs(e): return [e[1]] if e[0]=='v' else [j for a in e[1:] if isinstance(a,(tuple,list)) for j in vs(a)]
b0=min(R.int); assert sorted(R.int)==sorted(P.int) and R.n==P.n; e0=b0-2*NB-0; f0=b0-NB
y=x.copy(); e=x[e0:e0+NB]; f=x[f0:f0+NB]; y[:NB]=np.hypot(e,f); y[NB:NB+e0]=x[:e0]; th=np.arctan2(f,e)
# unwrap angles along lines
adj={}
for k in range(P.m):
    if P.con[k] and P.con[k][0]!='n':
        t=sorted({j-f0 for j in vs(P.con[k]) if f0<=j<f0+NB})
        if len(t)==2: adj.setdefault(t[0],set()).add(t[1]); adj.setdefault(t[1],set()).add(t[0])
seen={0}; st=[0]
while st:
    i=st.pop()
    for j in adj.get(i,()):
        if j not in seen: seen.add(j); th[j]=th[i]+(th[j]-th[i]+np.pi)%(2*np.pi)-np.pi; st.append(j)
th=-th; y[f0:f0+NB]=th; print('polar point: cost %.4f'%objective(P,y),'violation %.2e'%violation(P,y),'original cost %.4f'%objective(R,x),'violation %.2e'%violation(R,x),'buses reached',len(seen))
pickle.dump((o,y),open(sys.argv[5],'wb'))
if len(sys.argv)>6:
    import collections
    v=[]
    for k in range(P.m):
        a=activity(P,k,y); v.append(max(P.cl[k]-a,a-P.cu[k],0))
    v=np.array(v); bad=np.nonzero(v>1e-6)[0]; print('bad rows',len(bad)); print(collections.Counter(('nl' if P.con[k][0]!='n' else 'lin',len(P.J[k]),round(P.cl[k],3),round(P.cu[k],3)) for k in bad).most_common(8))
    for k in bad[:3]: print(k,v[k],str(P.con[k])[:900],P.J[k],P.cl[k],P.cu[k])
    ks=[k for k in range(R.m) if R.con[k][0]!='n'][:2]
    for k in ks: print('R',str(R.con[k])[:900],R.J[k],R.cl[k])
