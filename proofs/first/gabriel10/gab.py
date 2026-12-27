"""gabriel09/10: parse into tank-time nodes. nodes: list of dict(I=inventory var, In={f:(origin)}, Out={f:sign}, ...)"""
import sys; sys.path[:0]=['work','.']
from show import *; import numpy as np
def lin_nl(e,sg,bl):
    st=[(e,sg)]
    while st:
        e,sg=st.pop(); o=e[0]
        if o=='+': st+=[(a,sg) for a in e[1:]]
        elif o=='-': st+=[(e[1],sg),(e[2],-sg)]
        elif o=='neg': st.append((e[1],-sg))
        elif o=='*':
            a,b=e[1],e[2]
            if a[0]=='n': st.append((b,sg*float(a[1])))
            else: assert a[0]=='v' and b[0]=='v',e; bl.append((a[1],b[1],sg))
        else: raise ValueError(e)
def parse(nm):
    P=read(nm); B=set(P.int); nl=[];ln=[];oth=[]
    for k in range(P.m):
        r={j:c for j,c in P.J[k].items() if c}
        if P.con[k] and P.con[k][0]!='n': bl=[]; lin_nl(P.con[k],1.,bl); assert P.cl[k]==P.cu[k]; nl.append((k,bl,r,P.cl[k]))
        elif P.cl[k]==P.cu[k]: ln.append((k,r,P.cl[k]))
        else: oth.append(k)
    left={}; 
    for k,bl,r,c in nl:
        for a,b,s in bl: left.setdefault(a,0); left[a]+=1
    return P,B,nl,ln,oth
if __name__=='__main__':
    P,B,nl,ln,oth=parse(sys.argv[1]); C=set(a for _,bl,_,_ in nl for a,b,s in bl); fl=set(b for _,bl,_,_ in nl for a,b,s in bl); print('conc vars',len(C),min(C),max(C),'flow/inv vars',len(fl),'overlap',len(C&fl))
    lk={k:(set(r),r,c) for k,r,c in ln}; cnt={}; ex=0; new=[]
    for k,bl,r,c in nl:
        S={b for a,b,s in bl}|{a for a,b,s in bl}|set(r); z=max(lk,key=lambda q:len(lk[q][0]&S)); Z=lk[z][0]; bl=[(a,b,s) if b in Z else (b,a,s) for a,b,s in bl]; assert all(b in Z and a not in Z for a,b,s in bl) and set(r)<=Z; cnt.setdefault(z,[]).append(k); new.append((k,bl,r,c))
    nl=new; C={a for _,bl,_,_ in nl for a,b,s in bl}; fl={b for _,bl,_,_ in nl for a,b,s in bl}; print('conc',len(C),min(C),max(C),'flows',len(fl),'overlap',len(C&fl)); lk={k:v for k,v in lk.items()}
    print('linear eq rows',len(ln),'matched',len(cnt),'nl per linear',sorted({len(v) for v in cnt.values()}),'ambiguous',ex)
    un=[k for k in lk if k not in cnt]; print('unmatched linear',len(un)); 
    for k in un[:4]+un[-4:]: print('  ',{('b' if j in B else '')+str(j):v for j,v in list(lk[k][1].items())[:40]},lk[k][2])
    import collections; pt=collections.Counter()
    for k in oth:
        r={j:c for j,c in P.J[k].items() if c}; pt[(len(r),tuple(sorted((round(v,4),'B' if j in B else ('C' if j in C else ('F' if j in fl else 'x'))) for j,v in r.items())),P.cl[k],P.cu[k])]+=1
    for a,b in pt.most_common(20): print(b,a)
    q=[k for k in cnt][0]; print('sample tank rows: linear',lk[q][1],lk[q][2]); [print('   nl',nl_[1][:6],dict(list(nl_[2].items())[:8]),nl_[3]) for nl_ in nl if nl_[0] in cnt[q]]
    q=[k for k in cnt][20]; print('sample tank rows: linear',lk[q][1],lk[q][2]); [print('   nl',nl_[1][:14],dict(list(nl_[2].items())[:8]),nl_[3]) for nl_ in nl if nl_[0] in cnt[q]]
    og=[(P.vn[j],c,P.lb[j],P.ub[j]) for j,c in P.g.items() if c]; cc=collections.Counter((round(c,4),'B' if j in B else ('C' if j in C else ('F' if j in fl else 'x')),P.lb[j],P.ub[j]) for j,c in P.g.items() if c); print('obj',cc.most_common(25)); print('conc bounds',collections.Counter((P.lb[j],P.ub[j]) for j in C).most_common(8)); print('flow bounds',collections.Counter((P.lb[j],P.ub[j]) for j in fl).most_common(12)); print('x kinds',P.n-len(B)-len(C)-len(fl))
