"""repeat of the mpbp_21 bound with other seeds; finished parts are skipped; python run_parts.py K"""
import subprocess,os,sys,time,re
T=[("T:0:57",),("T:73:999",)]+[("T:%d:%d"%(t,t),) for t in (58,59,60,72,71,70,69,68,67,66,65,64,63,61)]+[("T:62:62","S:0:20"),("T:62:62","S:21:21"),("T:62:62","S:22:999")]
K=int(sys.argv[1]); run={}; q=list(enumerate(T)); PY=sys.executable; os.makedirs("runs/h",exist_ok=True)
while q or run:
    for p in [p for p in run if p.poll() is not None]:
        n=run.pop(p); t=[l for l in open("runs/h/%s.log"%n) if l.startswith("RESULT")]; print(time.strftime("%H:%M"),n,t[-1].strip()[:260] if t else "NO RESULT",flush=True)
    while q and len(run)<K:
        i,a=q.pop(0); n="_".join(a).replace(":","_"); f="runs/h/%s.log"%n
        if os.path.exists(f) and re.search("^RESULT",open(f).read(),re.M): continue
        run[subprocess.Popen(["nice","-n","10",PY,"-W","ignore","programs/cls.py","21","14000",str(9100+i),"m4.35;0;","v","cut=12571","th=1e-3",*a],stdout=open(f,"w"),stderr=subprocess.STDOUT,env=dict(os.environ,MC="0",TAG="r_"+n,OMP_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1"))]=n
    time.sleep(3)
print("QUEUE DONE",flush=True)
