from tally import *; from lit26 import *
for nm,D in (('M41',M41),('KAN',KAN),('ALVIZ',ALV)):
    print('==',nm)
    for n,(l,u) in D.items():
        if n not in L: print(n,'not in our 522'); continue
        s,sg,lp,lb,bp,bd=info(n); st='closed' if n in al else 'one-solver' if n in one else 'open'; c=[]
        if bd is not None and sg*(bd-u)>1e-6*max(1,abs(u))*1.0: c.append('OUR BOUND PASSES THEIR VALUE by %.1e'%(abs(bd-u)/max(abs(u),1e-9)))
        if bp is not None and sg*(l-bp)>1e-6*max(1,abs(l)): c.append('OUR POINT BEATS THEIR BOUND by %.1e'%(abs(bp-l)/max(abs(l),1e-9)))
        print('%-15s %-10s ours %s | point %s | theirs %.10g..%.10g | label: %s %s'%(n,st,bd,bp,l,u,L[n]['literature']['status'],c or ''))
print('listed-bound audit, in our 522:',[(n,'closed' if n in al else 'one-solver' if n in one else 'open',L[n]['best_live_bound']) for n in BADL if n in L])
