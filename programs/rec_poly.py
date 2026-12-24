from ledger import *; import verify as V, math
up=lambda b:float(np.nextafter(float(b),np.inf))
for n in (25,50,75,100):
    r,th=V.polygon_point(n); a,v,u=V.polygon_check(n); P=read('polygon%d'%n); assert P.n==2*n and len(r)==len(th)==n
    x=[*r,*th]; x=[min(max(q,P.lb[j]),P.ub[j]) for j,q in enumerate(x)]; print(n,'model obj',objective(P,x),'area',a,'viol %.1e'%violation(P,x),end=' ')
    if violation(P,x)<=1e-12:
        q=rec('polygon%d'%n,-up(u)-1e-15,'theorem',('Reinhardt 1922 (odd n)' if n%2 else 'Foster-Szabo 2007 upper bound (even n)')+'; new explicit point: regular odd polygon'+('' if n%2 else ' plus one vertex'),x=x); print('gap %.2e'%q['relgap'],'closed',q['closed'],'listed',q['listed_primal'])
