"""check.py state.json T [every] [seconds] [part parts] : second check of the branch and bound.  Own reader of the .gms file, own bound (chk.cpp); the LP of bb.py only supplies multipliers, which may be any numbers.
1. the leaves of each class cover the whole box of positions (the tree is rebuilt from the leaves);  2. interchangeable centres are numbered by their first coordinate, which shrinks cells or leaves nothing;  3. bound of every `every`-th leaf >= T."""
import re,sys,json,os,time,ctypes as ct,numpy as np
R=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../../programs')); HERE=os.path.dirname(os.path.abspath(__file__)); S=open(R+'/data/minlplib/x_gms/dosemin3d.gms').read()
def read():
    A=[]; 
    for i in range(491):
        t=re.sub(r'\s','',S[S.index('\ne%d..'%(495+i)):].split(';')[0]); row=[]
        # text form per dose: q a1 b1 k1 .001 c0 [s0] c1 [s1] c2 [s2] a2 b2 k2 .001 c0 [s0] ...
        for part in re.split(r'\*x49[45]\+',re.sub(r'^e\d+\.\.-\(','',t))[:2]:
            q=re.match(r'\((-?[\d.]+)',part)[1]; e=re.findall(r'([-+][\d.]+(?:[eE]-?\d+)?|\(-?[\d.]+)\*errorf\(\((-?[\d.]+)\)\+([\d.]+)\*sqrt\(0\.001((?:\+sqr\(\(-?[\d.]+\)\+(?:[\d.]+\*)?x\d+\)){3})',part); assert len(e)==2; o=[float(q)]; g=[]
            for a,b,k,sq in e:
                o+=[-float(a.strip('(')),-float(b),float(k)]
                for c,s in re.findall(r'\((-?[\d.]+)\)\+(?:([\d.]+)\*)?x',sq): g+=[-float(c),float(s or 1)]
            row+=o+g
        A.append(row)
    return np.array(A)
SHOT=[(0,0),(1,0),(0,1),(1,1),(1,2),(0,3),(0,4),(1,5)]; W0=[78,57,98.]; W1=[102,79,119.]; 
def order(o):
    """chains of centres with the same usable shots (own derivation): numbering them by the first coordinate loses nothing"""
    u={k:sorted(t for i,(t,c) in enumerate(SHOT) if c==k and i!=o) for k in range(6)}; return [[k for k in range(6) if u[k]==v] for v in ([0],[1],[0,1]) if sum(u[k]==v for k in range(6))>1]
def shrink(c,o):
    """part of the cells that can hold a solution with ordered first coordinates"""
    c=[(np.array(a),np.array(b)) for a,b in c]
    for ch in order(o):
        for n,k in enumerate(ch): c[k][0][0]=max(c[j][0][0] for j in ch[:n+1])
        hi=[c[j][1][0] for j in ch]
        for n,k in enumerate(ch): c[k][1][0]=min(hi[n:])
    return None if any((a>b).any() for a,b in c) else c
def covered(L,lo,hi):
    """L: leaves (18 lower, 18 upper ends) inside [lo,hi]; True if they are the end boxes of a tree of cuts of [lo,hi]"""
    st=[(np.arange(len(L[0])),lo,hi)]
    while st:
        I,a,b=st.pop()
        if len(I)==0: return False
        if len(I)==1:
            if (L[0][I[0]]!=a).any() or (L[1][I[0]]!=b).any(): return False
            continue
        for d in range(18):
            x,y=L[0][I,d],L[1][I,d]; c=[z for z in np.unique(y) if z<b[d] and ((y<=z)|(x>=z)).all()]
            if c: z=c[0]; l=y<=z; b1=b.copy(); b1[d]=z; a1=a.copy(); a1[d]=z; st+=[(I[l],a,b1),(I[~l],a1,b)]; break
        else: return False
    return True
if __name__=='__main__':
    f,T=sys.argv[1],float(sys.argv[2]); ev=int(sys.argv[3]) if len(sys.argv)>3 else 1; TL=float(sys.argv[4]) if len(sys.argv)>4 else 1e9; pa,ps=(int(sys.argv[5]),int(sys.argv[6])) if len(sys.argv)>6 else (0,1); t0=time.time(); import bb
    A=np.ascontiguousarray(read()); print('own reading of the file equals the array of bb.py:',(A==bb.Q).all()); so=HERE+'/scratch/chk%d.so'%os.getpid(); assert os.system(f'c++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC -o {so} {HERE}/chk.cpp -lm')==0; C=ct.CDLL(so); os.remove(so); dp=ct.POINTER(ct.c_double); P=lambda a:a.ctypes.data_as(dp); C.data(491,P(A)); cw=[-float(x) for x in re.findall(r'(-[\d.]+)\*x(?:494|495)\b',re.sub(r'\s','',S[S.index('\ne493..'):].split(';')[0]))]
    D=json.load(open(f)); assert len(cw)==2; ok=True
    for o in (0,1,4,5):
        L=[l for l in D['leaf'] if l[0]==o]; X=np.array([[c[0] for c in l[1]] for l in L]).reshape(len(L),18) if L else np.zeros((0,18)); Y=np.array([[c[1] for c in l[1]] for l in L]).reshape(len(L),18) if L else X
        op=[l for l in D['open'] if l[0]==o]; X2=np.array([[c[0] for c in l[1]] for l in op]).reshape(len(op),18); Y2=np.array([[c[1] for c in l[1]] for l in op]).reshape(len(op),18)
        c=covered((np.vstack([X,X2]),np.vstack([Y,Y2])),np.tile(W0,6).astype(float),np.tile(W1,6).astype(float)); sw=all(shrink(l[1],o) is None for l in L if l[2] is None); print('class',o,'interchangeable centres',order(o),'leaves',len(L),'open',len(op),'cover the box:',c,'exchange leaves valid:',sw); ok&=c and sw and not op
    J=[l for l in D['leaf'] if l[2] is not None]
    if 'NEAR' in os.environ:      # only leaves of class 1 within this distance (mm, largest coordinate) of the best point, or MARGIN: only leaves with a stored margin below this
        x=np.load(HERE+'/point.npz')['C'].copy(); 
        for ch in order(1): x[ch]=x[ch][np.argsort(x[ch][:,0])]
        far=lambda l:max(max(0,a[d]-x[k][d],x[k][d]-b[d]) for k,(a,b) in enumerate(l[1]) for d in range(3)); J=[l for l in J if l[0]==1 and far(l)<=float(os.environ['NEAR'])]; print('leaves near the best point',len(J))
    if 'MARGIN' in os.environ: J=[l for l in J if l[2]-T<float(os.environ['MARGIN'])]; print('leaves with a small margin',len(J))
    J=J[::ev][pa::ps]; good=0; bad=[]; bx=0; fb=0
    TRY=[(1e-7,{}),(2e-6,{}),(4e-6,{}),(1e-7,dict(full=True)),(2e-6,dict(tiny=1e-4))]; retry=0     # searches for multipliers; ANY multipliers give a valid bound, a leaf counts when one of them passes the whole check
    for l in J:
        if time.time()-t0>TL: break
        o,ce,_=l; cells=shrink(ce,o); assert cells is not None; why=[]
        for a,(dT,kw) in enumerate(TRY):
            r=bb.node(cells,o,T+dT,(),**kw); fb+='full' in kw; retry+=a==1
            if r[4] is None: why.append('no multipliers'); continue
            lam,mu,nu=r[4]; lam=np.clip(lam,0,1); assert (mu>=0).all() and nu>=0; c=np.ascontiguousarray(lam-mu+nu); base=lam.sum()-2*mu.sum(); lft=base-T-1e-6; b1,info=bb.bound(lam,mu,nu,cells,o,max(1e-6,.5*(r[0]-T)),mx=400000)
            if not b1>T: why.append('bound-T %.1e'%(b1-T)); continue
            # goals for the six maxima: first program's values plus an equal share of what is left
            u=[1.6*info[k][0] for k in range(6)]; sh=(lft-sum(u))/6; fine=sh>0
            if not fine: why.append('share %.1e'%sh); continue
            for k in range(6):
                s=[i for i in range(8) if SHOT[i][1]==k and i!=o]
                if not s: continue
                ty=np.array([SHOT[i][0] for i in s],dtype=np.int32); K=np.array([-nu*cw[SHOT[i][0]] for i in s]); n=ct.c_int(); v=C.below(len(s),ty.ctypes.data_as(ct.POINTER(ct.c_int)),P(K),P(c),P(cells[k][0]),P(cells[k][1]),ct.c_double((u[k]+sh)/1.6),2000000,ct.byref(n)); bx+=n.value
                if v!=1: fine=False; why.append('centre %d code %d share %.1e'%(k,v,sh)); break
            if fine: break
        else: bad.append(ce); print('NOT CONFIRMED',o,why,flush=True); continue
        good+=1
    print('leaves confirmed',good,'of',len(J),'selected (every %d, part %d of %d), not confirmed'%(ev,pa,ps),len(bad),'more than one search',retry,'long searches',fb,'boxes',bx,'%.0fs'%(time.time()-t0)); print('SECOND CHECK PASSED: penalty >= %r'%T if ok and not bad and good==len(J) and ev==1 and ps==1 and not {'NEAR','MARGIN'}&set(os.environ) else 'partial check, no failure' if not bad else 'FAILED')
