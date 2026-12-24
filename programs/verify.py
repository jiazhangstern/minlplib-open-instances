"""Solver-free pilot on open MINLPLib instances (standard library only).

elecN     : exact rational dual bound (Delsarte-Yudin LP bound, Hermite certificate)
polygonN  : explicit feasible point + Reinhardt's upper bound (theorem, cited)
knp3-12   : Fejes Toth bound (theorem, cited)
hadamardN : Hadamard / Ehlich-Wojtas bounds (theorems, cited); n=6 enumerated in hadamard6.c
"""
from fractions import Fraction as F
from math import sqrt, sin, cos, tan, pi, atan2, hypot

# ---------- Thomson problem: min sum_{i<j} 1/|xi-xj| on S^2 ----------
# With t = <x,y>, f(t) = (2-2t)^(-1/2). If h <= f on [-1,1) and h = sum h_k P_k with h_k >= 0
# for k >= 1, then sum_{i<j} f >= (N^2 h_0 - N h(1))/2.
# Take h = Hermite interpolant of f (value+slope at t_i, optionally value only at -1).
# Remainder = f^(m)(xi)/m! * (t+1)^e * prod (t-t_i)^2 >= 0 as all derivatives of f are > 0.
# Nodes t = 1 - s^2/2 with s rational give f = 1/s, f' = 1/s^3: everything is rational.
def newton(ss, end):
    z, val, der = [], [], []
    if end: z.append(-1 if isinstance(ss[0], float) else F(-1)); val.append(1/(z[0]*0+2)); der.append(None)
    for s in ss:
        t = 1 - s*s/2
        z += [t, t]; val += [1/s]*2; der += [1/s**3]*2
    n = len(z); c = val[:]; col = val[:]
    for j in range(1, n):
        new = []
        for i in range(n-j):
            new.append(der[i] if z[i+j] == z[i] else (col[i+1]-col[i])/(z[i+j]-z[i]))
        col = new; c[j] = col[0]
    return z, c

def monomial(z, c):
    p = [c[-1]]
    for k in range(len(c)-2, -1, -1):
        q = [0*c[0]]*(len(p)+1)
        for i, a in enumerate(p): q[i+1] += a; q[i] -= z[k]*a
        q[0] += c[k]; p = q
    return p

def legendre_coeffs(p):          # exact: strip leading Legendre polynomials
    P = [[F(1)], [F(0), F(1)]]
    for k in range(1, len(p)):
        a = [F(0)] + [F(2*k+1, k+1)*x for x in P[k]]
        for i, x in enumerate(P[k-1]): a[i] -= F(k, k+1)*x
        P.append(a)
    p = p[:]; h = [F(0)]*len(p)
    for k in range(len(p)-1, -1, -1):
        h[k] = p[k]/P[k][k]
        for i in range(k+1): p[i] -= h[k]*P[k][i]
    return h

def start_nodes(N, k):           # roots of P_k + c*sum_{j<k}(2j+1)P_j, c = 1/(N-k^2)
    c = 1.0/(N-k*k)
    def q(t):
        a, b, s = 1.0, t, 1.0
        for j in range(1, k):
            s += (2*j+1)*b; a, b = b, ((2*j+1)*t*b - j*a)/(j+1)
        return b + c*s
    M = 20000; xs = [-1 + 2*i/M for i in range(M+1)]; r = []
    for a, b in zip(xs, xs[1:]):
        if q(a)*q(b) < 0:
            for _ in range(60):
                m = (a+b)/2
                if q(a)*q(m) <= 0: b = m
                else: a = m
            r.append((a+b)/2)
    return r

def certify(N, ss, end):
    z, c = newton(ss, end); h = legendre_coeffs(monomial(z, c))
    ok = all(x >= 0 for x in h[1:])
    return ok, (N*N*h[0] - N*sum(h))/2

def yudin(N):
    best = None
    for k in range(3, 16):
        if k*k >= N: break
        ts = start_nodes(N, k)
        for end in (False, True):
            ss = [F(round(sqrt(2-2*t)*10**6), 10**6) for t in ts]
            def B(v): return certify(N, v, end)
            ok, b = B(ss); step = F(1, 50)
            for _ in range(60 if N <= 50 else 14):   # coordinate ascent on the exact bound
                moved = False
                for i in range(len(ss)):
                    for d in (step, -step):
                        v = ss[:]; v[i] += d
                        if not 0 < v[i] < 2 or len(set(v)) < len(v): continue
                        ok2, b2 = B(v)
                        if (ok2, b2) > (ok, b) if ok2 >= ok else False: ss, ok, b, moved = v, ok2, b2, True
                if not moved: step /= 3
                if step < F(1, 10**5): break
            if ok and (best is None or b > best[0]): best = (b, k, end, ss)
    return best

# ---------- largest polygon with n vertices and diameter <= 1 ----------
def polygon_point(n):
    m = n if n % 2 else n-1                    # regular m-gon, m odd, diameter 1
    R = 1/(2*cos(pi/(2*m)))
    V = [(R*cos(2*pi*i/m), R*sin(2*pi*i/m)) for i in range(m)]
    if n % 2 == 0:                             # extra vertex at distance 1 from the opposite vertex
        a = pi/m; V.append(((1-R)*cos(a), (1-R)*sin(a)))
        V.sort(key=lambda p: atan2(p[1], p[0]) % (2*pi))
    o = V[m//2 if n % 2 else n//2]; V = [(x-o[0], y-o[1]) for x, y in V if (x, y) != o]
    base = [atan2(y, x) for x, y in V]
    ref = atan2(sum(y for x, y in V), sum(x for x, y in V))
    pts = sorted((((a-ref+pi) % (2*pi)) - pi, hypot(*p)) for a, p in zip(base, V))
    th0 = pts[0][0]
    th = [a-th0 for a, r in pts] + [pi]; r = [r for a, r in pts] + [0.0]
    return r, th

def polygon_check(n):
    r, th = polygon_point(n)
    area = 0.5*sum(r[i+1]*r[i]*sin(th[i+1]-th[i]) for i in range(n-1))
    viol = max([r[i]**2+r[j]**2-2*r[i]*r[j]*cos(th[i]-th[j])-1 for i in range(n) for j in range(i)]
               + [th[i]-th[i+1] for i in range(n-1)] + [x-1 for x in r] + [-x for x in r] + [-th[0], th[-2]-pi])
    return area, viol, (n/2*(sin(pi/n)-tan(pi/(2*n))) if n % 2 else n/2*sin(pi/n)-(n-1)/2*tan(pi/(2*n-2)))

if __name__ == "__main__":
    print("== Thomson (min). columns: listed dual | exact certified dual | listed primal | gap left")
    for N, db, pb in ((25, 90.2276, 243.8128), (50, 359.0297, 1055.1823), (100, 1429.5003, 4448.3506), (200, 5744.7143, 18438.8769)):
        b, k, end, ss = yudin(N)
        ok, b2 = certify(N, ss, end); assert ok and b2 == b
        print(f"elec{N}: {db} | {float(b):.4f} | {pb} | {100*(pb-float(b))/float(b):.3f}%   (degree {2*k-1+(1 if end else 0)}, node at -1: {end})")
    print("== Polygon (max area). columns: listed primal | new primal | max violation | Reinhardt (odd n) / Foster-Szabo (even n) bound | listed bound | gap left")
    for n, pb, db in ((25, .7798, 5.7997), (50, .7839, 15.2677), (75, .7845, 24.8736), (100, .7851, 33.9989)):
        a, v, u = polygon_check(n)
        print(f"polygon{n}: {pb} | {a:.8f} | {v:.1e} | {u:.8f} | {db} | {100*(u-a)/a:.6f}%")
    print("== knp3-12 (max): Fejes Toth bound", 4-1/sin(pi*12/(6*10))**2, " listed primal 1.1056, listed dual 2.2807")
    print("== hadamard_7: Hadamard bound", F(8**4, 2**7), "listed primal 32, dual 721")
    print("== hadamard_9: Ehlich-Wojtas bound", F(2*9*8**4, 2**9), "listed primal 144, no dual listed")
