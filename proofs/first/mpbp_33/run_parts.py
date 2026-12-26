"""repeat of the mpbp_33 bound with other seeds; finished parts are skipped; python run_parts.py K"""
import subprocess,os,sys,time,re
SP=[(0,27)]+[(s,s) for s in range(28,37)]+[(37,999)]      # numbers of transfers from supplies: a complete partition
T=[("T:0:33",),("T:45:999",),("T:44:44",),("T:43:43",),("T:42:42",),("T:41:41",),("T:34:34",),("T:40:40",)]+[("T:%d:%d"%(t,t),"S:%d:%d"%s) for t in (36,37,38,39) for s in SP]+[("T:35:35",)]
K=int(sys.argv[1]); run={}; q=list(enumerate(T)); PY=sys.executable; os.makedirs("runs/h",exist_ok=True); SPEC="m0.45,0.45977011494252873"
while q or run:
    for p in [p for p in run if p.poll() is not None]:
        n=run.pop(p); t=[l for l in open("runs/h/%s.log"%n) if l.startswith("RESULT")]; print(time.strftime("%H:%M"),n,t[-1].strip()[:260] if t else "NO RESULT",flush=True)
    while q and len(run)<K:
        i,a=q.pop(0); n="_".join(a).replace(":","_"); f="runs/h/%s.log"%n
        if os.path.exists(f) and re.search("^RESULT",open(f).read(),re.M): continue
        run[subprocess.Popen(["nice","-n","10",PY,"-W","ignore","programs/cls.py","33","14000",str(7100+i),SPEC,"v","cut=8040","th=1e-3","ph",*a],stdout=open(f,"w"),stderr=subprocess.STDOUT,env=dict(os.environ,MC="0",TAG="r_"+n))]=n
    time.sleep(3)
print("QUEUE DONE",flush=True)
