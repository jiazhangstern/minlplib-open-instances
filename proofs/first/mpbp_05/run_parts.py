"""repeat of the mpbp_05 proof on another machine: every part with other seeds; python run_parts.py K  (K processes) ; finished parts are skipped, so it can be started again"""
import subprocess,os,sys,time,re
L='mL;mL;'; PY=sys.executable; os.makedirs('runs/h',exist_ok=True)
T=[(69,999),(68,68),(67,67),(66,66),(65,65),(64,64),(62,62),(63,63),(61,61),(60,60),(59,59),(58,58),(57,57),(56,56),(55,55),(0,54)]; K=int(sys.argv[1]); run={}; q=list(enumerate(T))
while q or run:
    for p in [p for p in run if p.poll() is not None]:
        n=run.pop(p); t=[l for l in open('runs/h/%s.log'%n) if l.startswith('RESULT')]; print(time.strftime('%H:%M'),n,t[-1].strip()[:240] if t else 'NO RESULT',flush=True)
    while q and len(run)<K:
        i,(a,b)=q.pop(0); n='T%d_%d'%(a,b); f='runs/h/%s.log'%n
        if os.path.exists(f) and re.search('^RESULT',open(f).read(),re.M): continue
        run[subprocess.Popen(['nice',PY,'-W','ignore','programs/cls.py','05','14000',str(3100+i),L,'v','cut=7676.88','th=1e-3','T:%d:%d'%(a,b)],stdout=open(f,'w'),stderr=subprocess.STDOUT,env=dict(os.environ,MC='1',TAG='h_'+n,OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1'))]=n
    time.sleep(3)
print('QUEUE DONE',flush=True)
