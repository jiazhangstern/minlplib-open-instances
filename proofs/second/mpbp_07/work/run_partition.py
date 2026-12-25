"""solve every part of a stored partition and check that the parts cover everything.  run from the folder above work/
python work/run_partition.py partitions/mpbp_NN.json K [first_seed] [OUTDIR] [--thin]     (--thin: equations not widened; K = parts solved at the same time, one thread each)"""
import sys,json,os,re,subprocess,time; f=sys.argv[1]; K=int(sys.argv[2]); D=json.load(open(f)); n=D['instance'][5:]; A_=[a for a in sys.argv[3:] if a!='--thin']; s0=int(A_[0]) if A_ else D['first_seed']; out=A_[1] if len(A_)>1 else 'runs/full_'+n; os.makedirs(out,exist_ok=True)
EX=lambda c: [] if '--thin' in sys.argv else ['th=%g'%c.get('margin',1e-3),'dl=4.5e-5']       # widened equations, see mpc.py
env=dict(os.environ,OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1'); todo=list(enumerate(D['parts'])); todo.sort(key=lambda q:-q[1]['earlier_seconds']); run={}; bad=0; t0=time.time()
while todo or run:
    while todo and len(run)<K:
        i,c=todo.pop(0); fn='%s/part_%02d.log'%(out,i)
        if os.path.exists(fn) and re.search(r'^RESULT',open(fn).read(),re.M): continue
        a=[D['instance'][5:] if D['script']=='ph.py' else D['instance'],str(c['time_limit']),str(s0+i)]+[o for o in c['options'] if not o.startswith('fix=')]+EX(c)+[o for o in c['options'] if o.startswith('fix=')]+['v']; h=open(fn,'w'); h.write('COMMAND python work/%s %s\n'%(D['script'],' '.join(a))); h.flush(); run[subprocess.Popen([sys.executable,'-u','work/'+D['script']]+a,stdout=h,stderr=subprocess.STDOUT,env=env)]=(i,fn)
    for p in [p for p in run if p.poll() is not None]:
        i,fn=run.pop(p); r=re.search(r'^RESULT .*$',open(fn).read(),re.M); bad+=r is None; print('part',i,r.group(0)[:230] if r else 'NO RESULT, exit code %s'%p.returncode,flush=True)
    time.sleep(.5)
print('all parts done in %.0fs, parts without a result: %d'%(time.time()-t0,bad))
chk=['work/phrec.py',n,out+'/part_*.log'] if D['script']=='ph.py' else ['work/'+D.get('check','cov.py'),n,out+'/part_*.log']; print('coverage check: python '+' '.join(chk),flush=True); subprocess.run([sys.executable]+chk,env=dict(env,PHREC='-dry'))
