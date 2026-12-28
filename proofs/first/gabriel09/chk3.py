from static import *; import glob
for fn in [OUT+'best_%s.npy'%NM]+(sorted(glob.glob('../gab/x_*.npy')+glob.glob('../gab/e_*.npy')) if NM=='gabriel10' else []): print(os.path.basename(fn),check(fn))
