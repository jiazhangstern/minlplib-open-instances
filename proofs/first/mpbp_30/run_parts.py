"""repeat of the mpbp_30 bound with other seeds; finished parts are skipped; python run_parts.py K"""
import subprocess,os,sys,time,re
T=[(0,39),(51,999),(50,50),(49,49),(48,48),(45,45),(46,46),(44,44),(43,43),(47,47),(42,42),(41,41),(40,40)]; K=int(sys.argv[1]); run={}; q=list(enumerate(T)); PY=sys.executable; os.makedirs('runs/h',exist_ok=True)
while q or run:
    for p in [p for p in run if p.poll() is not None]:
        n=run.pop(p); t=[l for l in open('runs/h/%s.log'%n) if l.startswith('RESULT')]; print(time.strftime('%H:%M'),n,t[-1].strip()[:240] if t else 'NO RESULT',flush=True)
    while q and len(run)<K:
        i,(a,b)=q.pop(0); n='T%d_%d'%(a,b); f='runs/h/%s.log'%n
        if os.path.exists(f) and re.search('^RESULT',open(f).read(),re.M): continue
        run[subprocess.Popen(['nice','-n','10',PY,'-W','ignore','programs/cls.py',"30","14000",str(6300+i),"mL;mL;/mL;mL;",'v','cut=8290','th=1e-3','T:%d:%d'%(a,b)],stdout=open(f,'w'),stderr=subprocess.STDOUT,env=dict(os.environ,MC="1",TAG='r_'+n))]=n
    time.sleep(3)
print('QUEUE DONE',flush=True)
