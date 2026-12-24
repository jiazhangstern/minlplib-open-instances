import sys,traceback; sys.path.insert(0,'./sonet')
from solve import *
for nm in sys.argv[1:]:
    P=read(nm)
    try: n,d,p,cap,base,sg,x=(parse_A if P.m>1000 else parse_B2)(P)
    except Exception as e: print(nm,'FAIL',traceback.format_exc()[-400:]); continue
    d=[[Fr(str(c)) if not isinstance(c,Fr) else c for c in r] for r in d]; p=[[Fr(str(c)) if not isinstance(c,Fr) else c for c in r] for r in p]
    L=math.lcm(*[c.denominator for r in d+p for c in r],cap.denominator); f=f'{ROOT}/sonet/{nm}.txt'
    open(f,'w').write(f'{n} {int(cap*L)}\n'+'\n'.join(' '.join(str(int(c*L)) for c in r) for r in d+p)+'\n')
    print(nm,n,float(cap),L,subprocess.run([ROOT+'/sonet/cnt',f],capture_output=True,text=True).stdout.strip(),flush=True)
