"""exact hydraulics (mpmath, 40 digits) of the listed designs: head limits and velocity limits, no tolerance"""
from wbchk import *; import mpmath as mp; mp.mp.dps=40
raw=open('data/minlplib/x_gms/waternd_blacksburg.gms').read()
for i in (1,2,3):
    s_=sol('data/minlplib/x_sol/minlplib/sol/waternd_blacksburg.p%d.sol'%i); des={}
    for q in PQ:
        d=[b for b in area[pipe[q][1]] if s_.get(b,0)>.5]; des[q]=d[0]
    c=sum(cost[d] for d in des.values()); al=mp.mpf('1.852')
    A={q:mp.mpf(area[pipe[q][1]][des[q]]) for q in PQ}; Kq={q:1/(mp.mpf(pipe[q][0])*(mp.mpf('1.27323954473516')*A[q])**mp.mpf('2.435')) for q in PQ}
    V=sorted(dem); h={v:mp.mpf(s_[v]) for v in V}; h[src]=mp.mpf(H0); D_={v:mp.mpf(dem[v])/1000 for v in V}
    q_={q:mp.mpf(s_.get(q,0)) for q in PQ}
    for it in range(60):        # Newton on (flows, heads)
        F=[]; n1=len(PQ); n=n1+len(V); J=mp.zeros(n); r=mp.zeros(n,1)
        for a_,q in enumerate(PQ):
            C,Ar,u,w=pipe[q]; z=q_[q]; sg=1 if z>=0 else -1; r[a_]=Kq[q]*sg*abs(z)**al-(h[u]-h[w]); J[a_,a_]=Kq[q]*al*max(abs(z),mp.mpf(10)**-12)**(al-1)
            if u!=src: J[a_,n1+V.index(u)]=-1
            if w!=src: J[a_,n1+V.index(w)]=1
        for b_,v in enumerate(V):
            r[n1+b_]=sum(-cc*q_[q] for q,cc in inc[v].items())-D_[v]
            for q,cc in inc[v].items(): J[n1+b_,PQ.index(q)]=-cc
        dx=mp.lu_solve(J,-r)
        for a_,q in enumerate(PQ): q_[q]+=dx[a_]
        for b_,v in enumerate(V): h[v]+=dx[n1+b_]
        if mp.norm(dx)<mp.mpf(10)**-30: break
    lo=sorted((h[v]-mp.mpf(B[v]['lo']),v) for v in V); hi=min((mp.mpf(B[v]['up'])-h[v],v) for v in V); ve=sorted((2*A[q]-abs(q_[q]),q) for q in PQ)
    print('design',i,'cost %.4f'%c,'iterations',it,'residual',mp.nstr(mp.norm(r),3),'| smallest head margins',[(v,mp.nstr(m,6)) for m,v in lo[:3]],'upper',mp.nstr(hi[0],5),'| smallest velocity margins',[(q,mp.nstr(m,6)) for m,q in ve[:3]],flush=True)
