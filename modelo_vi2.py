import numpy as np
from scipy.optimize import brentq
EPS = 0.1
def xf(mu): return (-1 + np.sqrt(1 - 4 * EPS**2 * mu)) / (2 * EPS)
def raio(r0, t, mu):
    k = 1 / (1 - mu)
    return (k + (r0**-2 - k) * np.exp(-2 * EPS * (1 - mu) * t)) ** -0.5
def orbita_X(x0, y0, mu, t):
    """Fluxo exato de X_mu a partir de (x0,y0), nos tempos t (pode ser negativo)."""
    u, v = x0, y0 - 1
    r0, f0 = np.hypot(u, v), np.arctan2(v, u)
    r = raio(r0, t, mu)
    return r * np.cos(f0 + t), 1 + r * np.sin(f0 + t)
def pouso(x0, mu, tmax=2 * np.pi + 1.0, sentido=+1):
    """De (x0,0) segue X (sentido=+1 futuro) até voltar a Sigma. Devolve (t, x) ou None."""
    ts = np.linspace(1e-6, tmax, 4000) * sentido
    x, y = orbita_X(x0, 0.0, mu, ts)
    i = np.where((y[:-1] > 0) & (y[1:] <= 0))[0]
    if len(i) == 0: return None
    i = i[0]
    g = lambda t: orbita_X(x0, 0.0, mu, t)[1]
    t = brentq(g, ts[i], ts[i + 1])
    return t, orbita_X(x0, 0.0, mu, t)[0]
def F(x0, mu):
    p = pouso(x0, mu); return np.nan if p is None else p[1]
def Delta(s, a, mu):
    """s < min(0,2a): costura a partir de x = xf + s."""
    x = xf(mu) + s
    return F(xf(mu) + 2 * a - s, mu) - x
def ciclos_costura(a, mu, smin=-2.5, n=2500):
    smax = min(0.0, 2 * a) - 1e-7
    ss = np.linspace(smin, smax, n); d = np.array([Delta(s, a, mu) for s in ss])
    out = []
    for i in range(n - 1):
        if np.isfinite(d[i]) and np.isfinite(d[i + 1]) and d[i] * d[i + 1] < 0:
            r = brentq(lambda s: Delta(s, a, mu), ss[i], ss[i + 1]); e = 1e-6
            sl = (Delta(r + e, a, mu) - Delta(r - e, a, mu)) / (2 * e)
            out.append((r, "estavel" if sl < 0 else "instavel"))
    return out
def _raiz(g, lo, hi, n=200):
    ms = np.linspace(lo, hi, n)
    v = [g(m) for m in ms]; v = [1e3 if not np.isfinite(x) else x for x in v]
    for i in range(n - 1):
        if v[i] * v[i + 1] < 0:
            G = lambda m: (lambda x: 1e3 if not np.isfinite(x) else x)(g(m))
            return brentq(G, ms[i], ms[i + 1], xtol=1e-13)
    raise ValueError("sem raiz")
def limiares(a):
    if a > 0:
        g4 = lambda m: F(xf(m) + a, m) - xf(m)
        g2 = lambda m: F(xf(m) + 2 * a, m) - xf(m)
        m4 = _raiz(g4, 1e-9, 0.6); m2 = _raiz(g2, 1e-9, 0.9)
        def mn(m, devx=False):
            ss = np.linspace(-2.5, -1e-7, 2500)
            d = np.array([Delta(s, a, m) for s in ss]); d[~np.isfinite(d)] = np.inf
            i = int(np.argmin(d))
            from scipy.optimize import minimize_scalar
            lo, hi = ss[max(i - 1, 0)], ss[min(i + 1, len(ss) - 1)]
            f = lambda s: Delta(s, a, m) if np.isfinite(Delta(s, a, m)) else 1e9
            r = minimize_scalar(f, bounds=(lo, hi), method="bounded")
            return r.x if devx else r.fun
        m1 = _raiz(mn, m2, 0.9)
        return dict(m1=m1, m2=m2, m4=m4, s_sn=mn(m1, True))
    g3 = lambda m: F(xf(m), m) - (xf(m) + 2 * a)
    g5 = lambda m: F(xf(m), m) - (xf(m) + a)
    return dict(m3=_raiz(g3, -3.0, -1e-9, 600), m5=_raiz(g5, -3.0, -1e-9, 600))
