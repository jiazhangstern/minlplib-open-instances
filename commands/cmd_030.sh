# recorded: hadamard_6, hadamard_7, hadamard_8, hadamard_9, knp3-12, knp4-24, maxmin
cd . && cat > rec_pilot.py <<'EOF'
"""ledger entries backed by published theorems (cls 'theorem') or exact rational certificates from verify.py (cls 'rigorous')."""
import sys,math; from ledger import *; import verify as V; from fractions import Fraction as F
up=lambda b:float(np.nextafter(float(b),np.inf)); dn=lambda b:float(np.nextafter(float(b),-np.inf)); out=[]
def R(*a,**k): r=rec(*a,**k); out.append((r['name'],r['listed_dual'],r['new_dual'],r['listed_primal'],'gap %.2e'%r['relgap'],'closed' if r['closed'] else '')); return r
which=sys.argv[1]
if which=='thm':
    for n in (25,50,75,100):
        a,v,u=V.polygon_check(n); assert v<1e-12
        R('polygon%d'%n,-up(u)-1e-15,'theorem','Reinhardt 1922 (odd n)' if n%2 else 'Foster-Szabo 2007 upper bound (even n); explicit point area %.10f'%a)
    R('knp3-12',up(4-1/math.sin(math.pi*12/60)**2)+1e-15,'theorem','Fejes Toth bound, attained by the icosahedron')
    R('knp4-24',1.0,'theorem','24-cell is an optimal spherical code (de Laat, Leijenhorst, de Muinck Keizer, arXiv 2404.18794)')
    R('hadamard_6',9.,'exact','own enumeration hadamard6.c'); R('hadamard_7',32.,'theorem','Hadamard bound, exact'); R('hadamard_9',144.,'theorem','Ehlich-Wojtas bound')
    R('hadamard_8',56.,'theorem','maximal determinant of order 9 is 7*2^11 (Ehlich-Zeller)')
    T_=table().set_index('name'); m={10:.421279543983903,12:.388730126323020,13:.366096007696425,14:.348915260374019}
    for n in (10,12,14): R('pointpack%d'%n,m[n]**2+1e-13,'theorem','proved optimal packing of %d points in the unit square (Peikert et al. 1992, computer-assisted)'%n)
    R('maxmin',-m[13]-1e-13,'theorem','proved optimal packing of 13 points in the unit square (Peikert et al. 1992); extra corner constraint only restricts')
else:
    N=int(which); b,k,end,ss=V.yudin(N); ok,b2=V.certify(N,ss,end); assert ok and b2==b; R('elec%d'%N,dn(b),'rigorous','Delsarte-Yudin bound, exact rational Hermite certificate of degree %d'%(2*k-1+(1 if end else 0)))
for o in out: print(*o)
EOF
.venv/bin/python rec_pilot.py thm; for N in 25 50 100 200; do perl -e 'alarm 110; exec @ARGV' .venv/bin/python rec_pilot.py $N & done; wait; .venv/bin/python status.py
