"""dosemin2d parser: shots (index i=0..7, width w=0..3) with intensity t_{iw}<=1.8 b_{iw}, sum b<=3, position (X_i,Y_i); dose at 85 points = sum t*D_w(distance); 1<=dose<=2; objective = sum Tot_w t - sum dose.  Extracts D_w, the points and checks every row has this form."""
import re,numpy as np
from math import erf as _e,sqrt
def erf(x): return .5*(1+_e(x/2**.5))      # GAMS errorf = standard normal distribution function
t=open('data/minlplib/x_gms/dosemin2d.gms').read(); i=t.index(';',t.index('Variables')); parts=re.split(r'\n\s*\n?e(\d+)\.\.',t[i:]); E={int(parts[i]):re.sub(r'\s+','',parts[i+1]) for i in range(1,len(parts)-1,2)}
num=r'\(?(-?[\d.]+(?:[eE][-+]?\d+)?)\)?'
pat=re.compile(r'\('+num+r'\+\('+num+r'\*errorf\('+num+r'\+'+num+r'\*sqrt\(sqr\('+num+r'\+x(\d+)\)\+sqr\('+num+r'\+x(\d+)\)\)\)\)-'+num+r'\*errorf\('+num+r'\+'+num+r'\*sqrt\(sqr\('+num+r'\+x(\d+)\)\+sqr\('+num+r'\+x(\d+)\)\)\)\)\*x(\d+)')
C=None; pts=[]
for k in range(3,88):
    e=E[k]; M=pat.findall(e); assert len(M)==32,(k,len(M),e[:300]); rest=pat.sub('@',e); assert re.fullmatch(r'-\(?@(\+@){31}\)\+x%d=E=0;.*'%(k-2),rest),rest[-80:]; row=[]
    for n,m in enumerate(M):
        a=[float(z) for z in (m[0],m[1],m[2],m[3],m[8],m[9],m[10])]; px,py=-float(m[4]),-float(m[6]); assert (float(m[11]),float(m[13]))==(-px,-py) and m[5]==m[12] and m[7]==m[14]; assert int(m[15])==119+n and int(m[5])==151+n//4 and int(m[7])==159+n//4; row.append((a,px,py))
    assert len({(r[1],r[2]) for r in row})==1; pts.append((row[0][1],row[0][2])); c=[r[0] for r in row]; C=C or c[:4]; assert all(c[n]==C[n%4] for n in range(32))
pts=np.array(pts); C=np.array(C); TOT=[float(z) for z in re.findall(r'-([\d.]+)\*x(\d+)',E[1])[i][0:1] for i in range(4)] if False else [float(re.findall(r'-([\d.]+)\*x%d\b'%(119+n),E[1])[0]) for n in range(4)]; assert all(float(re.findall(r'-([\d.]+)\*x%d\b'%(119+n),E[1])[0])==TOT[n%4] for n in range(32))
bnd=dict(re.findall(r'(x\d+\.(?:lo|up))=([-\d.eE]+)',re.sub(r'\s+','',t))); 
def D(w,r):
    a=C[w]; return a[0]+a[1]*erf(a[2]+a[3]*r)-a[4]*erf(a[5]+a[6]*r)
if __name__=='__main__':
    print('points',len(pts),'x',pts[:,0].min(),pts[:,0].max(),'y',pts[:,1].min(),pts[:,1].max(),'TOT',TOT); print('position bounds',{(bnd.get('x%d.lo'%j),bnd.get('x%d.up'%j)) for j in range(151,159)},{(bnd.get('x%d.lo'%j),bnd.get('x%d.up'%j)) for j in range(159,167)},'dose bounds',{(bnd.get('x%d.lo'%j),bnd.get('x%d.up'%j)) for j in range(1,86)}); print('coeff',C.tolist())
    for w in range(4): print(w,[round(D(w,r),3) for r in (0,2,4,6,8,10,12,15,20,30)]); 
    g={tuple(p) for p in pts}; print('\n'.join(''.join('#' if (x,y) in g else '.' for x in range(int(pts[:,0].min()),int(pts[:,0].max())+1)) for y in range(int(pts[:,1].min()),int(pts[:,1].max())+1)))
    import glob; print(glob.glob('data/minlplib/*/dosemin2d*'))
