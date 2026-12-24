#!/usr/bin/env python3
"""Fetch the MINLPLib files the programs read (about 250 MB) and put them where the programs expect them.

    python get_data.py            download and unpack
    python get_data.py DIR        use minlplib_nl.zip and minlplib_sol.zip already in DIR

Fills programs/data/minlplib and the data folders of proofs/second/*. MINLPLib: https://www.minlplib.org (CC BY 4.0)."""
import os, sys, zipfile, urllib.request, shutil, glob
here = os.path.dirname(os.path.abspath(__file__)); base = os.path.join(here, 'programs', 'data', 'minlplib'); src = sys.argv[1] if len(sys.argv) > 1 else base
URL = 'https://www.minlplib.org/'; os.makedirs(base, exist_ok=True)
GMS = ['blendgap', 'dosemin2d', 'dosemin3d', 'fct', 'quantum', 'worst', 'waternd_blacksburg', 'waternd_fossiron', 'waternd_fosspoly0', 'waternd_fosspoly1', 'waternd_hanoi', 'waternd_modena', 'waternd_pescara', 'waternd_shamir']
def get(name, dest):
    if os.path.exists(dest): return
    print('downloading', name, flush=True); tmp = dest + '.part'
    with urllib.request.urlopen(URL + name) as r, open(tmp, 'wb') as f: shutil.copyfileobj(r, f)
    os.replace(tmp, dest)
for z, d in (('minlplib_nl.zip', 'x_nl'), ('minlplib_sol.zip', 'x_sol')):
    p = os.path.join(src, z)
    if not os.path.exists(p): p = os.path.join(base, z); get(z, p)
    t = os.path.join(base, d)
    if not os.path.isdir(t): print('unpacking', z, flush=True); zipfile.ZipFile(p).extractall(t + '.part'); os.replace(t + '.part', t)
get('instancedata.csv', os.path.join(base, 'instancedata.csv')); get('minlplib.solu', os.path.join(base, 'minlplib.solu'))
os.makedirs(os.path.join(base, 'x_gms'), exist_ok=True)
for n in GMS: get('gms/%s.gms' % n, os.path.join(base, 'x_gms', n + '.gms'))
n = 0
for l in open(os.path.join(here, 'proofs', 'second', 'DATA_FILES.txt')):
    l = l.strip(); d = os.path.join(here, 'proofs', 'second', l); s = os.path.join(base, l.split('/data/minlplib/')[1])
    if os.path.exists(d): continue
    if not os.path.exists(s): print('not in the current library files:', l); continue
    os.makedirs(os.path.dirname(d), exist_ok=True); shutil.copyfile(s, d); n += 1
print('done;', n, 'files copied into proofs/second')
