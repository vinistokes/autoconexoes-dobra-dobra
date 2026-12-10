import numpy as np
from scipy.optimize import brentq

Y1 = 18.0
def c(b): return -9 - 2*b/3 + 3.5*np.sqrt(36 - 2*b)
def PiW(z, b):
    return (33 - 2*z - np.sqrt(1089 + 132*z - 12*z*z + 48*c(b))) / 4
def rho(x, a): return 2*a - x
def desce(x2, b):
    """X sobe de (x2,0), x2>=0, contorna por W e desce: devolve (z1, z2, x_chegada ou None)."""
    z1 = np.sqrt(36 + x2*x2); z2 = PiW(z1, b)
    if z2*z2 > 36: return z1, z2, -np.sqrt(z2*z2 - 36)
    return z1, z2, None
def Delta(x, a, b):
    """x<min(0,2a): costura. Delta = chegada(rho(x)) - x  (>0: volta à direita)."""
    _, _, xc = desce(rho(x, a), b)
    return np.nan if xc is None else xc - x

def ciclos_costura(a, b, xmin=-5.0, n=4000):
    xmax = min(0.0, 2*a) - 1e-9
    xs = np.linspace(xmin, xmax, n)
    d = np.array([Delta(x, a, b) for x in xs])
    out = []
    for i in range(n-1):
        if np.isfinite(d[i]) and np.isfinite(d[i+1]) and d[i]*d[i+1] < 0:
            r = brentq(lambda x: Delta(x, a, b), xs[i], xs[i+1])
            e = 1e-6
            s = (Delta(r+e, a, b) - Delta(r-e, a, b)) / (2*e)
            # x maior (mais perto de 0) = mais interno. Delta>0 -> volta à direita (para dentro)
            out.append((r, "estavel" if s < 0 else "instavel"))
    return out

def limiares(a):
    if a > 0:
        b4 = brentq(lambda b: PiW(np.sqrt(36+a*a), b)**2 - 36, 1e-9, 5)
        b2 = brentq(lambda b: PiW(np.sqrt(36+4*a*a), b)**2 - 36, 1e-9, 10)
        from scipy.optimize import minimize_scalar
        def mn(b, devolve_x=False):
            xs = np.linspace(-5, -1e-6, 2000)
            d = np.array([Delta(x, a, b) for x in xs]); d[~np.isfinite(d)] = np.inf
            i = int(np.argmin(d)); lo, hi = xs[max(i-1, 0)], xs[min(i+1, len(xs)-1)]
            r = minimize_scalar(lambda x: Delta(x, a, b) if np.isfinite(Delta(x, a, b)) else 1e9,
                                bounds=(lo, hi), method="bounded")
            return r.x if devolve_x else r.fun
        b1 = brentq(mn, b2, 20 * a * a)
        return dict(b1=b1, b2=b2, b4=b4, x_sn=mn(b1, True))
    return dict(b3=-2*a*a, b5=-a*a/2)

def ciclo_classico(b):
    """beta>0: altura h>0 do vértice do ciclo clássico (parábola y=h+x^2/2)."""
    f = lambda h: PiW(np.sqrt(2*(Y1-h)), b) + np.sqrt(2*(Y1-h))
    return brentq(f, 1e-9, 17)
