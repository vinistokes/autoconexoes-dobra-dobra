# Retratos de fase numéricos do exemplo da Seção 4.2.2 (VI, duas zonas, sistema polar)
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
from scipy.optimize import brentq
from scipy.spatial import cKDTree
from contourpy import contour_generator
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modelo_vi2 import EPS, xf, orbita_X, pouso, F, ciclos_costura, limiares

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.serif": ["cmr10", "DejaVu Serif"],
    "axes.formatter.use_mathtext": True, "font.size": 9.0, "axes.labelsize": 9.0,
    "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0, "pdf.fonttype": 42,
})
# cores do diagrama de bifurcação VI (BIFURCACAOVIreal/main.tex)
COR = dict(orbita="#000000", fundo="#000000", critico="#C81E23", gamma1="#008000",
           gamma2="#6C006C", gamma3="#E67300", desliza="#2355BE",
           sigma_s="#008C9B", sigma_e="#D23C96")   # regiões: deslizante (ciano) e de escape (rosa)
_CORSIG = [COR["sigma_s"]]   # cor do segmento entre as dobras no retrato atual
LW_FUNDO, ALPHA_FUNDO, LW_ORB, LW_CICLO, LW_SIGMA, LW_DESLIZE = 0.45, 0.45, 0.95, 1.6, 0.85, 1.9
CM = 1 / 2.54
TAM_PAINEL = (0.47 * 15 * CM, 0.47 * 15 * CM * 0.80)
TAM_Z0 = (0.72 * 15 * CM, 0.72 * 15 * CM * 0.74)
MARGEM_IN = dict(esq=0.30, dir=0.06, baixo=0.23, cima=0.06)   # sem os rótulos x e y
SEP_FUNDO, SOBRA_MIN = 0.10, 0.09
JANELA = dict(xlim=(-1.75, 2.05), ylim=(-0.85, 2.5))


def liga_zoom(ax, axi, cor="0.35", lw=0.6):
    """Moldura da regiao ampliada e ligacao dos 4 vertices aos vertices correspondentes da lupa."""
    from matplotlib.patches import ConnectionPatch
    (x0, x1), (y0, y1) = axi.get_xlim(), axi.get_ylim()
    ax.indicate_inset((x0, y0, x1 - x0, y1 - y0), edgecolor=cor, linewidth=lw, alpha=1.0)
    for (xd, yd), (xa, ya) in (((x0, y0), (0, 0)), ((x1, y0), (1, 0)), ((x0, y1), (0, 1)), ((x1, y1), (1, 1))):
        cp = ConnectionPatch(xyA=(xd, yd), coordsA=ax.transData, xyB=(xa, ya), coordsB=axi.transAxes,
                             color=cor, linewidth=lw, zorder=4.5)
        ax.add_artist(cp)    # atrás da lupa: o trecho que vai aos cantos de trás fica escondido pela caixa

def _virg(v, pos=None):
    if abs(v) < 1e-12: return r"$0$"
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "$" + s.replace(".", "{,}") + "$"

_REG = {"ax": None, "curvas": []}
def setinha(ax, x, y, cor, frac=0.5, escala=8.0, z=8, lw=0.6, alpha=1.0):
    m = np.isfinite(y); x, y = x[m], y[m]
    if len(x) < 4: return
    i = max(1, min(len(x) - 2, int(len(x) * frac)))
    ax.annotate("", xy=(x[i + 1], y[i + 1]), xytext=(x[i], y[i]), zorder=z,
                arrowprops=dict(arrowstyle="-|>", color=cor, lw=lw, mutation_scale=escala,
                                shrinkA=0, shrinkB=0, alpha=alpha))
_AZUL = []   # trechos coloridos de Sigma no retrato atual: (x0, x1, cor)
def seta_sigma(ax, lo, hi, larg_pol, escala=8.0, z=8):
    """Seta de Sigma com a ponta centrada no trecho [lo, hi] (mesma folga visual dos dois lados).
    O fluxo deslizante aponta sempre para x crescente. Se cair num trecho colorido, herda a cor."""
    xl = ax.get_xlim(); L = 0.6 * escala / 72 / larg_pol * (xl[1] - xl[0])
    xm = 0.5 * (lo + hi); ponta = xm + 0.5 * L
    cor = _CORSIG[0]
    for u, v, c_ in _AZUL:
        u, v = min(u, v), max(u, v)
        for b, dentro_dir in ((v, -1), (u, +1)):          # ponta da seta cruzando a borda b do trecho
            if ponta - L < b < ponta:
                dentro = (b - (ponta - L) if dentro_dir < 0 else ponta - b) >= 0.5 * L
                if dentro_dir < 0: ponta = b - 0.15 * L if dentro else b + 1.15 * L
                else: ponta = b + 1.15 * L if dentro else b - 0.15 * L
        if u - 1e-12 <= ponta - 0.5 * L <= v + 1e-12: cor, z = c_, z + 1.5
    ax.annotate("", xy=(ponta, 0.0), xytext=(ponta - 1e-4 * (xl[1] - xl[0]), 0.0), zorder=z,
                arrowprops=dict(arrowstyle="-|>", color=cor, lw=0.6, mutation_scale=escala,
                                shrinkA=0, shrinkB=0))
def curva(ax, x, y, cor, lw, z=6, seta=None):
    x = np.asarray(x); y = np.asarray(y)
    ax.plot(x, y, color=cor, lw=lw, zorder=z, solid_capstyle="round")
    if ax is _REG["ax"]: _REG["curvas"].append((x, y))
    if seta is not None:
        for f in (seta if isinstance(seta, (list, tuple)) else [seta]):
            setinha(ax, x, y, cor, frac=f, z=z + 0.5 if cor == COR["orbita"] else 8)
def segmento(ax, x0, x1, cor):
    if ax is _REG["ax"]: _AZUL.append((x0, x1, cor))
    ax.plot([x0, x1], [0, 0], color=cor, lw=LW_DESLIZE, zorder=6, solid_capstyle="butt")

# ---------------- arcos exatos ----------------
def arco_Y(x0, x1, p):
    x = np.linspace(x0, x1, 300); return x, (x - p) ** 2 / 2 - (x0 - p) ** 2 / 2
def laco_X(x0, mu, tmax=2 * np.pi):
    """X a partir de (x0,0) até voltar a Sigma (ou até tmax). Devolve (x, y, pouso)."""
    pz = pouso(x0, mu)
    T = pz[0] if pz is not None else tmax
    t = np.linspace(0, T, 900); x, y = orbita_X(x0, 0.0, mu, t)
    return x, y, (pz[1] if pz is not None else None)
def circulo(mu):
    r = np.sqrt(1 - mu); t = np.linspace(-np.pi / 2, 3 * np.pi / 2, 900)
    return r * np.cos(t), 1 + r * np.sin(t)

def ciclo_costura(ax, s, a, mu, cor):
    x = xf(mu) + s; p = xf(mu) + a
    curva(ax, *arco_Y(x, 2 * p - x, p), cor, LW_CICLO, 7, seta=0.5)
    u, v, _ = laco_X(2 * p - x, mu); curva(ax, u, v, cor, LW_CICLO, 7, seta=[0.3, 0.75])

def desenha(ax, caso, a, mu, extra=None):
    _REG["ax"], _REG["curvas"] = ax, []
    _AZUL.clear()
    xl, yl = JANELA["xlim"], JANELA["ylim"]
    ax.set_xlim(*xl); ax.set_ylim(*yl)
    ax.axhline(0, color="black", lw=LW_SIGMA, zorder=3)
    x_f = xf(mu); p = x_f + a
    if abs(a) > 1e-12:
        lo, hi = min(x_f, p), max(x_f, p)
        _CORSIG[0] = COR["sigma_s"] if a < 0 else COR["sigma_e"]
        ax.plot([lo, hi], [0, 0], color=_CORSIG[0], lw=LW_DESLIZE, zorder=4, solid_capstyle="butt")
    p0 = pa = COR["orbita"]
    # ciclo clássico (mu > 0) ou Sigma-policiclo tangente (mu = 0)
    if mu > 0: curva(ax, *circulo(mu), COR["critico"], LW_CICLO, 7, seta=[0.25, 0.75])
    if abs(mu) < 1e-14:
        curva(ax, *circulo(0.0), COR["critico"], LW_CICLO, 7, seta=[0.25, 0.75]); p0 = COR["critico"]
    if caso == "beta1":
        ciclo_costura(ax, extra["s_sn"], a, mu, COR["gamma3"])
    else:
        for s, k in ciclos_costura(a, mu):
            ciclo_costura(ax, s, a, mu, COR["gamma1"] if k == "estavel" else COR["gamma2"])
    usa_Wu = True
    if caso in ("R3", "beta4", "R4", "beta2"):
        cor = COR["gamma2"]
        if caso == "beta2":
            y0 = 2 * p - x_f; curva(ax, *arco_Y(x_f, y0, p), cor, LW_CICLO, 7, seta=0.5)
        elif caso == "beta4":
            y0 = p; segmento(ax, x_f, p, cor); pa = cor
        else:
            lo, hi = (x_f + 1e-9, p - 1e-9) if caso == "R3" else (p + 1e-9, 2 * p - x_f - 1e-9)
            G = lambda y: (lambda v: 1e3 if not np.isfinite(v) else v)(F(y, mu) - x_f)
            y0 = brentq(G, lo, hi, xtol=1e-13)
            if caso == "R3": segmento(ax, x_f, y0, cor)
            else:
                segmento(ax, x_f, 2 * p - y0, cor)
                curva(ax, *arco_Y(2 * p - y0, y0, p), cor, LW_CICLO, 7, seta=0.5)
        u, v, _ = laco_X(y0, mu); curva(ax, u, v, cor, LW_CICLO, 7, seta=[0.3, 0.75]); p0 = cor
    if caso in ("R8", "beta5", "R9", "beta3"):
        cor = COR["desliza"]; usa_Wu = False
        u, v, x1 = laco_X(x_f, mu); curva(ax, u, v, cor, LW_CICLO, 7, seta=[0.3, 0.75])
        if caso in ("R9", "beta3"):
            curva(ax, *arco_Y(x1, 2 * p - x1, p), cor, LW_CICLO, 7, seta=0.5)
            if caso == "R9": segmento(ax, 2 * p - x1, x_f, cor)
        else:
            segmento(ax, x1, x_f, cor)
            if caso == "beta5": pa = cor
        p0 = cor
    if abs(mu) > 1e-14:
        t = np.linspace(-np.pi / 2, 0, 200); u, v = orbita_X(x_f, 0.0, mu, t)   # W^s
        curva(ax, u, v, COR["orbita"], LW_ORB, 5, seta=0.5)
        if usa_Wu:
            u, v, _ = laco_X(x_f + 1e-9, mu); curva(ax, u, v, COR["orbita"], LW_ORB, 5, seta=[0.3, 0.75])
    if abs(a) > 1e-12: seta_sigma(ax, min(x_f, p), max(x_f, p), EIXO_IN[0])
    ax.plot(x_f, 0, "o", color=p0, ms=3.4, mew=0, zorder=10)
    if abs(a) > 1e-12: ax.plot(p, 0, "o", color=pa, ms=3.4, mew=0, zorder=10)
    fundo(ax, a, mu)
    ax.xaxis.set_major_locator(MaxNLocator(5)); ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_formatter(FuncFormatter(_virg)); ax.yaxis.set_major_formatter(FuncFormatter(_virg))

# ---------------- fundo ----------------
EIXO_IN = [1.0, 1.0]
def _papel(x, y, passo):
    xl, yl = JANELA["xlim"], JANELA["ylim"]
    sx = EIXO_IN[0] / (xl[1] - xl[0]); sy = EIXO_IN[1] / (yl[1] - yl[0])
    m = np.isfinite(x) & np.isfinite(y); u, v = x[m] * sx, y[m] * sy
    if len(u) < 2: return np.empty((0, 2))
    d = np.concatenate([[0], np.cumsum(np.hypot(np.diff(u), np.diff(v)))])
    t = np.arange(0, d[-1] + 1e-12, passo)
    return np.column_stack([np.interp(t, d, u), np.interp(t, d, v)])
def _pedaco(x, y):
    """recorta a trajetória no primeiro trecho contínuo dentro de y>0 e da janela."""
    xl, yl = JANELA["xlim"], JANELA["ylim"]
    ok = (y > 0) & (x > xl[0]) & (x < xl[1]) & (y < yl[1])
    if not ok.any(): return None
    return ok
def candidatos_sup(mu):
    xl, yl = JANELA["xlim"], JANELA["ylim"]
    out = []
    t = np.linspace(-np.pi, np.pi, 700)
    for x0 in np.linspace(xl[0] + 0.05, xl[1] - 0.05, 30):
        for y0 in np.linspace(0.04, yl[1] - 0.05, 22):
            x, y = orbita_X(x0, y0, mu, t)
            ok = (y > 0) & (x > xl[0] - 0.01) & (x < xl[1] + 0.01) & (y < yl[1] + 0.01)
            i0 = 350                                   # trecho contínuo em torno da semente
            a = i0
            while a > 0 and ok[a - 1]: a -= 1
            b = i0
            while b < len(t) - 1 and ok[b + 1]: b += 1
            if b - a > 20: out.append([np.column_stack([x[a:b + 1], y[a:b + 1]])])
    return out
def candidatos_inf(a, mu):
    xl, yl = JANELA["xlim"], JANELA["ylim"]; p = xf(mu) + a
    xg = np.linspace(*xl, 320); yg = np.linspace(yl[0], 0, 200)
    X, Y = np.meshgrid(xg, yg); Z = Y - (X - p) ** 2 / 2
    gen = contour_generator(X, Y, Z)
    return [[l for l in gen.lines(lv) if len(l) >= 2] for lv in np.linspace(Z.min(), Z.max(), 400)[1:-1]]
def fundo(ax, a, mu):
    passo = SEP_FUNDO / 5; xl, yl = JANELA["xlim"], JANELA["ylim"]
    obst = [_papel(x, y, passo) for x, y in _REG["curvas"]]
    xs = np.linspace(*xl, 300); ys = np.linspace(*yl, 300)
    for yy in (0.0, yl[0], yl[1]): obst.append(_papel(xs, 0 * xs + yy, passo))
    for xx in xl: obst.append(_papel(0 * ys + xx, ys, passo))
    obst = np.vstack([o for o in obst if len(o)])
    for cand_l in (candidatos_sup(mu), candidatos_inf(a, mu)):
        cand = []
        for linhas in cand_l:
            linhas = [l for l in linhas if len(l) >= 2]
            pts = [q for q in (_papel(l[:, 0], l[:, 1], passo) for l in linhas) if len(q)]
            if pts: cand.append((linhas, np.vstack(pts)))
        arv = cKDTree(obst); dist = [arv.query(P)[0] for _, P in cand]; esc = []
        while cand:
            ganho = [(-1 if np.mean(d < 0.45 * SEP_FUNDO) > 0.25 else passo * np.sum(d > SEP_FUNDO)) for d in dist]
            k = int(np.argmax(ganho))
            if ganho[k] < SOBRA_MIN: break
            linhas, P = cand.pop(k); dist.pop(k); esc.append(linhas)
            arv = cKDTree(P); dist = [np.minimum(d, arv.query(c_[1])[0]) for c_, d in zip(cand, dist)]
            obst = np.vstack([obst, P])
        for linhas in esc:
            for l in linhas:
                ax.plot(l[:, 0], l[:, 1], color=COR["fundo"], lw=LW_FUNDO, alpha=ALPHA_FUNDO, zorder=1)
                seta_fundo(ax, l, a, mu)
def seta_fundo(ax, l, a, mu):
    xl, yl = JANELA["xlim"], JANELA["ylim"]; x, y = l[:, 0], l[:, 1]
    if len(x) < 6: return
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x) / (xl[1] - xl[0]), np.diff(y) / (yl[1] - yl[0])))])
    if s[-1] < 0.2: return
    for i in sorted(range(1, len(x) - 1), key=lambda i: abs(s[i] - s[-1] / 2)):
        if abs(y[i]) > 0.05 * (yl[1] - yl[0]) and xl[0] + 0.04 * 3.9 < x[i] < xl[1] - 0.04 * 3.9: break
    else: return
    if y[i] > 0:
        u, v = x[i], y[i] - 1; r2 = u * u + v * v
        fu, fv = -v + EPS * u * (1 - mu - r2), u + EPS * v * (1 - mu - r2)
    else:
        fu, fv = 1.0, x[i] - xf(mu) - a
    tx, ty = x[i + 1] - x[i - 1], y[i + 1] - y[i - 1]
    i0, i1 = (i - 1, i + 1) if tx * fu + ty * fv >= 0 else (i + 1, i - 1)
    ax.annotate("", xy=(x[i1], y[i1]), xytext=(x[i0], y[i0]), zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=COR["fundo"], lw=0.5, alpha=ALPHA_FUNDO + 0.2,
                                mutation_scale=5.5, shrinkA=0, shrinkB=0))
def salvar(caminho, caso, a, mu, tam, extra=None):
    W, H = tam; m = MARGEM_IN
    EIXO_IN[0], EIXO_IN[1] = W - m["esq"] - m["dir"], H - m["baixo"] - m["cima"]
    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(left=m["esq"] / W, right=1 - m["dir"] / W, bottom=m["baixo"] / H, top=1 - m["cima"] / H)
    desenha(ax, caso, a, mu, extra)
    if caso in ZOOM_CASOS: lupa_vi2(ax, caso, a, mu)
    fig.savefig(caminho, dpi=200 if caminho.endswith(".png") else None); plt.close(fig)



def centro_seta_sigma(axi, l0, l1, zy):
    """Centro da seta de Sigma: no meio de [l0, l1], salvo se ali ela encostar numa órbita da lupa;
    nesse caso, o ponto livre mais próximo do meio. Devolve o subintervalo centrado nesse ponto."""
    curvas = []
    for ln in axi.get_lines():
        xs, ys = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        if len(xs) > 10:
            m = np.isfinite(xs) & np.isfinite(ys); xs, ys = xs[m], ys[m]
            o = np.argsort(xs); curvas.append((xs[o], ys[o]))
    def folga(xc):
        d = 1.0
        for xs, ys in curvas:
            if len(xs) and xs[0] <= xc <= xs[-1]:
                d = min(d, abs(np.interp(xc, xs, ys)) / (zy[1] - zy[0]))
        return d
    cand = np.linspace(l0 + 0.25 * (l1 - l0), l1 - 0.25 * (l1 - l0), 41)
    meio = 0.5 * (l0 + l1)
    livres = [c for c in cand if folga(c) >= 0.10]
    xc = min(livres, key=lambda c: abs(c - meio)) if livres else max(cand, key=folga)
    h = min(xc - l0, l1 - xc)
    return xc - h, xc + h

def canto_lupa(ax, w, h):
    """Lupa no canto inferior esquerdo; vai para o direito só se a esquerda esconder parte das curvas."""
    T = ax.transData + ax.transAxes.inverted(); melhor = None
    for x0 in (0.012, 0.988 - w):
        n = 0
        for x, y in _REG["curvas"]:
            m = np.isfinite(x) & np.isfinite(y)
            if not m.any(): continue
            P = T.transform(np.column_stack([x[m], y[m]]))
            n += np.sum((P[:, 0] > x0 - 0.01) & (P[:, 0] < x0 + w + 0.01) & (P[:, 1] < 0.018 + h + 0.01))
        if melhor is None or n < 0.5 * melhor[0]: melhor = (n, x0)
        if n < 60: break          # à esquerda, salvo se ela esconder um trecho visível das curvas
    return [melhor[1], 0.018, w, h]

ZOOM_CASOS = ("R7", "eixo_an", "R8", "beta5", "R9", "beta3", "R1",       # alpha < 0 (deslize)
              "R2", "eixo_ap", "R3", "beta4", "R4", "beta2", "R5", "beta1", "R6")  # alpha > 0 (escape)
def lupa_vi2(ax, caso, a, mu):
    """Lupa no canto inferior esquerdo, ampliando o segmento entre as dobras."""
    x_f = xf(mu); p = x_f + a
    lo, hi = min(x_f, x_f + 2 * a), max(x_f, x_f + 2 * a)
    zx = (lo - 0.12, hi + 0.12); zy = (-0.16, 0.14)
    axi = ax.inset_axes(canto_lupa(ax, 0.42, 0.22))
    # fundo: órbitas exatas de X em cima e parábolas de Y embaixo
    t = np.linspace(0, 3.0, 400)
    for y0 in np.linspace(0.04, zy[1] + 0.25, 9):
        u, v = orbita_X(zx[0] - 0.05, y0, mu, t)
        m = v > 0
        if m.any():
            k = np.argmax(~m) if (~m).any() else len(m)
            axi.plot(u[:k], v[:k], color=COR["fundo"], lw=LW_FUNDO, alpha=ALPHA_FUNDO, zorder=1)
    for x0 in np.linspace(x_f + 0.02, zx[1] + 0.3, 6):
        u, v = orbita_X(x0, 1e-9, mu, t)
        k = np.argmax(v <= 0) if (v[5:] <= 0).any() else len(v)
        axi.plot(u[:max(k, 2)], v[:max(k, 2)], color=COR["fundo"], lw=LW_FUNDO, alpha=ALPHA_FUNDO, zorder=1)
    Xg, Yg = np.meshgrid(np.linspace(*zx, 200), np.linspace(zy[0], 0, 100)); Z = Yg - (Xg - p) ** 2 / 2
    axi.contour(Xg, Yg, Z, levels=np.linspace(Z.min(), Z.max(), 9)[1:-1], colors=COR["fundo"],
                linewidths=LW_FUNDO, linestyles="solid", alpha=ALPHA_FUNDO, zorder=1)
    for ln in ax.get_lines():
        if ln.get_zorder() < 3: continue
        x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        mk = ln.get_marker()
        if mk not in (None, "None", "", " "):
            axi.plot(x, y, marker=mk, ls="none", color=ln.get_color(), ms=ln.get_markersize() + 0.4,
                     mew=0, zorder=ln.get_zorder() + 1); continue
        lw = ln.get_linewidth()
        if len(x) == 2 and x[0] == 0 and x[1] == 1:
            if np.allclose(y, 0): axi.axhline(0, color="black", lw=lw, zorder=2)
            continue
        axi.plot(x, y, color=ln.get_color(), lw=lw + (0.4 if len(x) == 2 else 0), zorder=ln.get_zorder(),
                 solid_capstyle="butt" if len(x) == 2 else "round")
        if len(x) > 10:
            mx, my = 0.07 * (zx[1] - zx[0]), 0.07 * (zy[1] - zy[0])   # setas longe da borda da lupa
            idx = np.where((x > zx[0] + mx) & (x < zx[1] - mx) & (y > zy[0] + my) & (y < zy[1] - my) & (np.abs(y) > 2 * my))[0]
            if len(idx) > 15:
                bl = max(np.split(idx, np.where(np.diff(idx) > 1)[0] + 1), key=len)
                if len(bl) > 15: setinha(axi, x[bl], y[bl], ln.get_color(), 0.5, escala=7.0, z=ln.get_zorder() + 0.5)
    if abs(a) > 1e-12:
        l0, l1 = min(x_f, p), max(x_f, p)
        axi.set_xlim(*zx); m0, m1 = centro_seta_sigma(axi, l0, l1, zy); seta_sigma(axi, m0, m1, 0.42 * EIXO_IN[0], escala=7.0, z=9)
    axi.set_xlim(*zx); axi.set_ylim(*zy); axi.set_xticks([]); axi.set_yticks([])
    axi.set_facecolor("white"); axi.set_zorder(20)
    for sp in axi.spines.values(): sp.set_linewidth(0.6); sp.set_edgecolor("0.35")
    liga_zoom(ax, axi)

# ---------------- casos ----------------
a_neg, a_pos = -0.5, 0.5
t_neg, t_pos = limiares(a_neg), limiares(a_pos)
CASOS = [  # (arquivo, caso, alpha, mu, rótulo)
    ("P01_origem",  "origem",  0.0,   0.0,   r"$\alpha=\beta=0$"),
    ("P02_eixo_bp", "eixo_bp", 0.0,   0.15,  r"$\alpha=0,\ \beta>0$"),
    ("P03_R7",      "R7",      a_neg, 0.15,  r"$R_7$"),
    ("P04_eixo_an", "eixo_an", a_neg, 0.0,   r"$\alpha<0,\ \beta=0$"),
    ("P05_R8",      "R8",      a_neg, 0.5 * t_neg["m5"], r"$R_8$"),
    ("P06_beta5",   "beta5",   a_neg, t_neg["m5"], r"$\beta=\beta_5(\alpha)$"),
    ("P07_R9",      "R9",      a_neg, 0.5 * (t_neg["m3"] + t_neg["m5"]), r"$R_9$"),
    ("P08_beta3",   "beta3",   a_neg, t_neg["m3"], r"$\beta=\beta_3(\alpha)$"),
    ("P09_R1",      "R1",      a_neg, 1.1 * t_neg["m3"], r"$R_1$"),
    ("P10_eixo_bn", "eixo_bn", 0.0,   -0.2,  r"$\alpha=0,\ \beta<0$"),
    ("P11_R2",      "R2",      a_pos, -0.5 * t_pos["m4"], r"$R_2$"),
    ("P12_eixo_ap", "eixo_ap", a_pos, 0.0,   r"$\alpha>0,\ \beta=0$"),
    ("P13_R3",      "R3",      a_pos, 0.5 * t_pos["m4"], r"$R_3$"),
    ("P14_beta4",   "beta4",   a_pos, t_pos["m4"], r"$\beta=\beta_4(\alpha)$"),
    ("P15_R4",      "R4",      a_pos, 0.5 * (t_pos["m4"] + t_pos["m2"]), r"$R_4$"),
    ("P16_beta2",   "beta2",   a_pos, t_pos["m2"], r"$\beta=\beta_2(\alpha)$"),
    ("P17_R5",      "R5",      a_pos, 0.5 * (t_pos["m2"] + t_pos["m1"]), r"$R_5$"),
    ("P18_beta1",   "beta1",   a_pos, t_pos["m1"], r"$\beta=\beta_1(\alpha)$"),
    ("P19_R6",      "R6",      a_pos, 1.6 * t_pos["m1"], r"$R_6$"),
]
ESPERADO = {"origem": (0, 0), "eixo_bp": (0, 0), "R7": (0, 0), "eixo_an": (0, 0), "R8": (0, 0),
            "beta5": (0, 0), "R9": (0, 0), "beta3": (0, 0), "R1": (1, 0), "eixo_bn": (1, 0),
            "R2": (1, 0), "eixo_ap": (1, 0), "R3": (1, 0), "beta4": (1, 0), "R4": (1, 0),
            "beta2": (1, 0), "R5": (1, 1), "R6": (0, 0)}
def conferir():
    assert 0 < t_pos["m4"] < t_pos["m2"] < t_pos["m1"] and t_neg["m3"] < t_neg["m5"] < 0
    for _, caso, a, mu, _ in CASOS:
        if caso == "beta1": continue
        cyc = ciclos_costura(a, mu)
        n = (sum(k == "estavel" for _, k in cyc), sum(k == "instavel" for _, k in cyc))
        assert n == ESPERADO[caso], (caso, n)
        x_f = xf(mu); p = x_f + a
        if caso in ("R8", "beta5", "R9", "beta3"):
            x1 = F(x_f, mu)
            ok = {"R8": p < x1 < x_f, "beta5": abs(x1 - p) < 1e-9,
                  "R9": 2 * p - x_f < x1 < p, "beta3": abs(x1 - (2 * p - x_f)) < 1e-9}[caso]
            assert ok, caso
        if caso in ("R7", "eixo_bp", "R6"):
            assert pouso(x_f + 1e-9, mu) is None, caso   # W^u não volta a Sigma
    print("Conferência dos 19 retratos: OK")

if __name__ == "__main__":
    conferir()
    out = sys.argv[1] if len(sys.argv) > 1 else "figvi422"; os.makedirs(out, exist_ok=True)
    so = sys.argv[2:] if len(sys.argv) > 2 else None
    for f, caso, a, mu, _ in CASOS:
        if so and f not in so: continue
        extra = {"s_sn": t_pos["s_sn"]} if caso == "beta1" else None
        salvar(os.path.join(out, f + (".png" if so else ".pdf")), caso, a, mu,
               TAM_Z0 if caso == "origem" else TAM_PAINEL, extra)
    print({k: round(v, 6) for k, v in {**t_neg, **t_pos}.items()})
