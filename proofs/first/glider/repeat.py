"""repeat.py N [THREADS] [NAME ...]: run the proved cell slices of logs/summary.txt again (all slices of one N, or only the named ones) with exactly the settings of the first line of logs/NAME.txt.
 The data file sl/d_NAME.bin (70 MB for N=100, 140 MB for N=200, 280 MB for N=400, so not in the repository) is made by prep2.py (N=400: prep4.py) first, 1 to 6 minutes. It only steers the accuracy: gl11 proves its bound for whatever numbers are in it.
 One line per slice goes to repeat_N.txt: RESULT of this run, RESULT recorded before, target.   Needs: g++ -O3 -march=native -frounding-math -fopenmp -pthread -std=c++17 -o gl11 gl11.cpp"""
import sys,re,os,subprocess,time
os.chdir(os.path.dirname(os.path.abspath(__file__))); N=int(sys.argv[1]); th=sys.argv[2] if len(sys.argv)>2 else '4'; only=sys.argv[3:]; sm='logs/summary.txt'; BEST={100:983842.2578,200:2420803.4572,400:3919914.5622}[N]; TG=BEST*(1+1e-4)/1e3; os.makedirs('sl',exist_ok=True)
for l in open(sm):
    m=re.search(r'^(\S+) OK .*RESULT N (\d+) h in \[([\d.]+), ([\d.]+)\].*<= ([-\d.]+) km',l)
    if not m or int(m[2])!=N or (only and m[1] not in only): continue
    n=m[1]; h=open('logs/%s.txt'%n).readline(); h0,dh,t0=re.search(r'h0 (\S+) dh (\S+) .* t0 (\S+) ',h).groups(); v=dict(re.findall(r'([A-Z0-9]+)=(\S+)',h.split('s) ',1)[1])); v['GC']='sl/r_'+n; v.setdefault('TGT','%.6f'%TG); d='sl/d_%s.bin'%n; t=time.time()
    if not os.path.exists(d): subprocess.run([sys.executable,'prep4.py' if N==400 else 'prep2.py',str(N),h0,d,'255' if n.endswith('b') else '295',dh],check=True,stdout=open('sl/p_%s.txt'%n,'w'),stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='1',NUMBA_NUM_THREADS=th,FC0=v.get('FC0','.1')))
    st='sl/rst_'+n; os.path.exists(st) and os.remove(st); o=subprocess.run(['./gl11',d,dh,t0,'0',th,st],capture_output=True,text=True,env=dict(os.environ,**v)).stdout; open('sl/r_%s.txt'%n,'w').write(o)
    q=re.findall(r'^RESULT.*',o,re.M); r=re.search(r'\[([\d.]+), ([\d.]+)\].*<= ([-\d.]+) km',q[-1]) if q else None; ok=bool(r) and float(r[3])<TG and float(r[1])<=float(m[3])+1e-6 and float(r[2])>=float(m[4])-1e-6
    s='%s %s now %s before %s target %.6f  %.0fs'%(n,'REPEATED' if ok else 'NOT REPEATED',r[3] if r else 'no result',m[5],TG,time.time()-t); print(s,flush=True); open('repeat_%d.txt'%N,'a').write(s+'\n')
    for e in (st,'sl/r_%s.V'%n):
        if os.path.exists(e): os.remove(e)
