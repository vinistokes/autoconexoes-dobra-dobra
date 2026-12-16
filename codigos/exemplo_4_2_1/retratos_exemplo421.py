# Retratos de fase numéricos do exemplo da Seção 4.2.1 (VI, três zonas)
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
from scipy.optimize import brentq
from scipy.spatial import cKDTree
from contourpy import contour_generator
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modelo_vi import c, PiW, desce, ciclos_costura, limiares, ciclo_classico, Y1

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
TAM_PAINEL = (0.47 * 15 * CM, 0.47 * 15 * CM * 0.78)
TAM_Z0 = (0.72 * 15 * CM, 0.72 * 15 * CM * 0.70)
MARGEM_IN = dict(esq=0.30, dir=0.06, baixo=0.23, cima=0.06)   # sem os rótulos x e y
SEP_FUNDO, SOBRA_MIN = 0.10, 0.09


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

# ---------------- escala vertical ----------------
L_ESC = 6.0
def fwd(y):
    y = np.asarray(y, float)
    return np.sign(y) * L_ESC * np.log1p(np.abs(y) / L_ESC)
def inv(t):
    t = np.asarray(t, float)
    return np.sign(t) * L_ESC * np.expm1(np.abs(t) / L_ESC)

JANELAS = {
    "comprimida": dict(xlim=(-9.5, 10.5), ylim=(-40, 300), yfun=True,
                       yticks=[-30, -10, 0, 10, 18, 50, 100, 200]),
    "local":      dict(xlim=(-6.5, 6.5), ylim=(-12, 26), yfun=False, yticks=None),
    "linear":     dict(xlim=(-8.5, 8.5), ylim=(-14, 240), yfun=False, yticks=None),
}

# ---------------- arcos ----------------
N = 400
def arco_X(x0, x1, h):           # y = h + x^2/2
    x = np.linspace(x0, x1, N); return x, h + x * x / 2
def arco_Y(x0, x1, h, a):        # y = h + (x-a)^2/2
    x = np.linspace(x0, x1, N); return x, h + (x - a) ** 2 / 2
def FW(x, b): return x ** 3 / 3 - 5.5 * x * x - c(b) * x
def arco_W(z0, z1, b):           # de (z0,18) a (z1,18) por cima
    x = np.linspace(z0, z1, N); return x, Y1 + FW(x, b) - FW(z0, b)
def volta_X(x2, b):
    """X sobe de (x2,0), passa por W e desce; devolve lista de arcos e a chegada em Sigma."""
    z1, z2, xc = desce(x2, b)
    arcos = [arco_X(x2, z1, -x2 * x2 / 2), arco_W(z1, z2, b)]
    if xc is not None:
        arcos.append(arco_X(z2, xc, Y1 - z2 * z2 / 2))
    return arcos, xc

# ---------------- desenho ----------------
_REG = {"ax": None, "curvas": [], "esc": None}

def setinha(ax, x, y, cor, frac=0.5, sentido=+1, escala=8.0, z=8):
    m = np.isfinite(y); x, y = x[m], y[m]
    if len(x) < 4: return
    i = max(1, min(len(x) - 2, int(len(x) * frac)))
    j = i + sentido
    ax.annotate("", xy=(x[j], y[j]), xytext=(x[i], y[i]), zorder=z,
                arrowprops=dict(arrowstyle="-|>", color=cor, lw=0.6, mutation_scale=escala,
                                shrinkA=0, shrinkB=0))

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
    if ax is _REG["ax"]: _REG["curvas"].append((np.asarray(x), np.asarray(y)))
    if seta is not None: setinha(ax, np.asarray(x), np.asarray(y), cor, frac=seta, z=z + 0.5 if cor == COR["orbita"] else 8)

def segmento(ax, x0, x1, cor, z=6):
    if ax is _REG["ax"]: _AZUL.append((x0, x1, cor))
    ax.plot([x0, x1], [0, 0], color=cor, lw=LW_DESLIZE, zorder=z, solid_capstyle="butt")

def ciclo_costura(ax, x, a, b, cor):
    curva(ax, *arco_Y(x, 2 * a - x, -(x - a) ** 2 / 2, a), cor, LW_CICLO, 7, seta=0.5)
    arcos, _ = volta_X(2 * a - x, b)
    for k, (u, v) in enumerate(arcos):
        curva(ax, u, v, cor, LW_CICLO, 7, seta=0.5 if k != 2 else 0.6)

def classico(ax, b, cor):
    h = ciclo_classico(b); s = np.sqrt(2 * (Y1 - h))
    curva(ax, *arco_X(-s, s, h), cor, LW_CICLO, 7, seta=0.5)
    curva(ax, *arco_W(s, -s, b), cor, LW_CICLO, 7, seta=0.5)

def tangente0(ax, b, cor):
    """Sigma-policiclo em beta = 0 (tangente a Sigma em 0)."""
    arcos, _ = volta_X(0.0, b)
    u, v = arcos[0]; curva(ax, u, v, cor, LW_CICLO, 7, seta=0.5)
    curva(ax, *arcos[1], cor, LW_CICLO, 7, seta=0.5)
    curva(ax, *arco_X(-6.0, 0.0, 0.0), cor, LW_CICLO, 7, seta=0.5)

def desenha(ax, caso, a, b, esc, extra=None):
    J = JANELAS[esc]
    _REG["ax"], _REG["curvas"], _REG["esc"] = ax, [], esc
    _AZUL.clear()
    if J["yfun"]: ax.set_yscale("function", functions=(fwd, inv))
    ax.set_xlim(*J["xlim"]); ax.set_ylim(*J["ylim"])
    ax.axhline(0, color="black", lw=LW_SIGMA, zorder=3)
    ax.axhline(Y1, color="black", lw=0.5, ls=(0, (4, 3)), zorder=3)
    if abs(a) > 1e-12:
        lo, hi = min(0, a), max(0, a)
        _CORSIG[0] = COR["sigma_s"] if a < 0 else COR["sigma_e"]
        ax.plot([lo, hi], [0, 0], color=_CORSIG[0], lw=LW_DESLIZE, zorder=4, solid_capstyle="butt")
    p0, pa = COR["orbita"], COR["orbita"]
    # estruturas coloridas
    if b > 0 and caso != "eixo_bp_vazio":
        classico(ax, b, COR["critico"])
    if abs(b) < 1e-14:
        tangente0(ax, b, COR["critico"]); p0 = COR["critico"]
    ciclos = [] if caso == "beta1" else ciclos_costura(a, b)
    if caso == "beta1":
        ciclo_costura(ax, extra["x_sn"], a, b, COR["gamma3"])
    for x, k in ciclos:
        ciclo_costura(ax, x, a, b, COR["gamma1"] if k == "estavel" else COR["gamma2"])
    if caso in ("R3", "beta4", "R4"):
        cor = COR["gamma2"]
        f = lambda y0: desce(y0, b)[1] ** 2 - 36
        y0 = a if caso == "beta4" else brentq(f, 1e-9, 2 * a - 1e-9)
        for u, v in volta_X(y0, b)[0]: curva(ax, u, v, cor, LW_CICLO, 7, seta=0.5)
        if caso == "R4":
            curva(ax, *arco_Y(2 * a - y0, y0, -(y0 - a) ** 2 / 2, a), cor, LW_CICLO, 7, seta=0.5)
            segmento(ax, 0, 2 * a - y0, cor)
        else:
            segmento(ax, 0, y0, cor)
        p0 = cor; pa = cor if caso == "beta4" else pa
    if caso == "beta2":
        cor = COR["gamma2"]
        curva(ax, *arco_Y(0, 2 * a, -a * a / 2, a), cor, LW_CICLO, 7, seta=0.5)
        for u, v in volta_X(2 * a, b)[0]: curva(ax, u, v, cor, LW_CICLO, 7, seta=0.5)
        p0 = cor
    if caso in ("R8", "beta5", "R9", "beta3"):
        cor = COR["desliza"]
        arcos, x1 = volta_X(0.0, b)
        for u, v in arcos: curva(ax, u, v, cor, LW_CICLO, 7, seta=0.5)
        if caso in ("R9", "beta3"):
            curva(ax, *arco_Y(x1, 2 * a - x1, -(x1 - a) ** 2 / 2, a), cor, LW_CICLO, 7, seta=0.5)
            if caso == "R9": segmento(ax, 2 * a - x1, 0, cor)
        else:
            segmento(ax, x1, 0, cor)
            if caso == "beta5": pa = cor
        p0 = cor
    # órbita que chega na dobra (0,0) por cima, pela esquerda (W^s), em preto
    if not (abs(b) < 1e-14):
        curva(ax, *arco_X(-6.0, 0.0, 0.0), COR["orbita"], LW_ORB, 5, seta=0.5)
        if caso not in ("R8", "beta5", "R9", "beta3"):
            arcos, _ = volta_X(0.0, b)   # W^u: uma volta
            for u, v in arcos: curva(ax, u, v, COR["orbita"], LW_ORB, 5, seta=0.5)
    if abs(a) > 1e-12: seta_sigma(ax, min(0, a), max(0, a), EIXO_IN[0])
    # pontos
    ax.plot(0, 0, "o", color=p0, ms=3.4, mew=0, zorder=10)
    if abs(a) > 1e-12: ax.plot(a, 0, "o", color=pa, ms=3.4, mew=0, zorder=10)
    fundo(ax, a, b, J)
    ax.xaxis.set_major_formatter(FuncFormatter(_virg))
    ax.yaxis.set_major_formatter(FuncFormatter(_virg))
    if J["yticks"]: ax.yaxis.set_major_locator(FixedLocator(J["yticks"]))

# ---------------- fundo ----------------
EIXO_IN = [1.0, 1.0]
def _papel(x, y, J, passo):
    xl, yl = J["xlim"], J["ylim"]
    T = fwd if J["yfun"] else (lambda v: np.asarray(v, float))
    sx = EIXO_IN[0] / (xl[1] - xl[0]); sy = EIXO_IN[1] / (T(yl[1]) - T(yl[0]))
    m = np.isfinite(x) & np.isfinite(y); u, v = x[m] * sx, T(y[m]) * sy
    if len(u) < 2: return np.empty((0, 2))
    d = np.concatenate([[0], np.cumsum(np.hypot(np.diff(u), np.diff(v)))])
    t = np.arange(0, d[-1] + 1e-12, passo)
    return np.column_stack([np.interp(t, d, u), np.interp(t, d, v)])

def fundo(ax, a, b, J):
    passo = SEP_FUNDO / 5
    xl, yl = J["xlim"], J["ylim"]
    obst = [_papel(x, y, J, passo) for x, y in _REG["curvas"]]
    xs = np.linspace(*xl, 300)
    for yy in (0.0, Y1, yl[0], yl[1]):
        obst.append(_papel(xs, 0 * xs + yy, J, passo))
    ys = np.linspace(*yl, 300)
    for xx in xl: obst.append(_papel(0 * ys + xx, ys, J, passo))
    obst = np.vstack([o for o in obst if len(o)])
    zonas = [
        ((0.0, min(Y1, yl[1])), lambda X, Y: Y - X * X / 2, lambda x, y: (1.0, x)),
        ((yl[0], 0.0), lambda X, Y: Y - (X - a) ** 2 / 2, lambda x, y: (1.0, x - a)),
    ]
    if yl[1] > Y1:
        zonas.append(((Y1, yl[1]), lambda X, Y: FW(X, b) - Y, lambda x, y: (-1.0, c(b) + 11 * x - x * x)))
    xg = np.linspace(*xl, 320)
    for (y0, y1), H, campo in zonas:
        yg = inv(np.linspace(fwd(y0), fwd(y1), 260)) if J["yfun"] else np.linspace(y0, y1, 260)
        Xg, Yg = np.meshgrid(xg, yg); Z = H(Xg, Yg)
        gen = contour_generator(Xg, Yg, Z)
        cand = []
        for lv in np.linspace(Z.min(), Z.max(), 500)[1:-1]:
            linhas = [l for l in gen.lines(lv) if len(l) >= 2]
            pts = [_papel(l[:, 0], l[:, 1], J, passo) for l in linhas]
            pts = [q for q in pts if len(q)]
            if pts: cand.append((linhas, np.vstack(pts)))
        arv = cKDTree(obst); dist = [arv.query(P)[0] for _, P in cand]
        esc = []
        while cand:
            ganho = [(-1 if np.mean(d < 0.45 * SEP_FUNDO) > 0.25 else passo * np.sum(d > SEP_FUNDO))
                     for d in dist]
            k = int(np.argmax(ganho))
            if ganho[k] < SOBRA_MIN: break
            linhas, P = cand.pop(k); dist.pop(k); esc.append(linhas)
            arv = cKDTree(P); dist = [np.minimum(d, arv.query(c_[1])[0]) for c_, d in zip(cand, dist)]
        for linhas in esc:
            for l in linhas:
                ax.plot(l[:, 0], l[:, 1], color=COR["fundo"], lw=LW_FUNDO, alpha=ALPHA_FUNDO, zorder=1)
                seta_fundo(ax, l, campo, J)

def seta_fundo(ax, seg, campo, J):
    xl, yl = J["xlim"], J["ylim"]
    T = fwd if J["yfun"] else (lambda v: np.asarray(v, float))
    xs, ys = seg[:, 0], seg[:, 1]
    if len(xs) < 6: return
    u, v = xs / (xl[1] - xl[0]), T(ys) / (T(yl[1]) - T(yl[0]))
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(u), np.diff(v)))])
    if s[-1] < 0.25: return
    for i in sorted(range(1, len(xs) - 1), key=lambda i: abs(s[i] - s[-1] / 2)):
        if abs(T(ys[i]) - T(0)) > 0.05 * (T(yl[1]) - T(yl[0])) and abs(T(ys[i]) - T(Y1)) > 0.04 * (T(yl[1]) - T(yl[0])) \
           and xl[0] + 0.04 * (xl[1] - xl[0]) < xs[i] < xl[1] - 0.06 * (xl[1] - xl[0]):
            break
    else:
        return
    fu, fv = campo(xs[i], ys[i]); tx, ty = xs[i + 1] - xs[i - 1], ys[i + 1] - ys[i - 1]
    i0, i1 = (i - 1, i + 1) if tx * fu + ty * fv >= 0 else (i + 1, i - 1)
    ax.annotate("", xy=(xs[i1], ys[i1]), xytext=(xs[i0], ys[i0]), zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=COR["fundo"], lw=0.5, alpha=ALPHA_FUNDO + 0.2,
                                mutation_scale=5.5, shrinkA=0, shrinkB=0))

def salvar(caminho, caso, a, b, esc, tam, extra=None):
    W, H = tam; m = MARGEM_IN
    EIXO_IN[0], EIXO_IN[1] = W - m["esq"] - m["dir"], H - m["baixo"] - m["cima"]
    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(left=m["esq"] / W, right=1 - m["dir"] / W, bottom=m["baixo"] / H, top=1 - m["cima"] / H)
    desenha(ax, caso, a, b, esc, extra)
    if caso in ZOOM_CASOS: lupa_vi(ax, caso, a, b)
    fig.savefig(caminho, dpi=300 if caminho.endswith(".png") else None)
    plt.close(fig)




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
def lupa_vi(ax, caso, a, b):
    """Lupa linear em torno do segmento entre as dobras, posta no interior dos ciclos."""
    lo, hi = min(0.0, 2 * a), max(0.0, 2 * a)
    zx = (lo - 0.8, hi + 0.8); zy = (-1.9, 1.6)
    axi = ax.inset_axes(canto_lupa(ax, 0.40, 0.30))
    # fundo linear dentro da lupa
    xg = np.linspace(*zx, 200)
    for H, y0, y1 in ((lambda X, Y: Y - X * X / 2, 0.0, zy[1]),
                      (lambda X, Y: Y - (X - a) ** 2 / 2, zy[0], 0.0)):
        Xg, Yg = np.meshgrid(xg, np.linspace(y0, y1, 120)); Z = H(Xg, Yg)
        axi.contour(Xg, Yg, Z, levels=np.linspace(Z.min(), Z.max(), 10)[1:-1], colors=COR["fundo"],
                    linewidths=LW_FUNDO, linestyles="solid", alpha=ALPHA_FUNDO, zorder=1)
    # copia as órbitas e estruturas do retrato principal
    for ln in ax.get_lines():
        if ln.get_zorder() < 3: continue
        x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        mk = ln.get_marker()
        if mk not in (None, "None", "", " "):
            axi.plot(x, y, marker=mk, ls="none", color=ln.get_color(), ms=ln.get_markersize() + 0.4,
                     mew=0, zorder=ln.get_zorder() + 1); continue
        lw = ln.get_linewidth()
        if len(x) == 2 and x[0] == 0 and x[1] == 1:   # axhline
            axi.axhline(0, color="black", lw=lw, zorder=2) if np.allclose(y, 0) else None; continue
        axi.plot(x, y, color=ln.get_color(), lw=lw + (0.4 if len(x) == 2 else 0), zorder=ln.get_zorder(),
                 solid_capstyle="butt" if len(x) == 2 else "round", ls=ln.get_linestyle())
        if len(x) > 10:
            mx, my = 0.07 * (zx[1] - zx[0]), 0.07 * (zy[1] - zy[0])   # setas longe da borda da lupa
            dentro = (x > zx[0] + mx) & (x < zx[1] - mx) & (y > zy[0] + my) & (y < zy[1] - my) & (np.abs(y) > 2 * my)
            idx = np.where(dentro)[0]
            if len(idx) > 15:
                quebras = np.where(np.diff(idx) > 1)[0]
                blocos = np.split(idx, quebras + 1)
                bl = max(blocos, key=len)
                if len(bl) > 15:
                    setinha(axi, x[bl], y[bl], ln.get_color(), 0.5, escala=7.0, z=ln.get_zorder() + 0.5)
    if abs(a) > 1e-12:
        l0, l1 = min(0, a), max(0, a)
        axi.set_xlim(*zx); m0, m1 = centro_seta_sigma(axi, l0, l1, zy); seta_sigma(axi, m0, m1, 0.40 * EIXO_IN[0], escala=7.0, z=9)
    axi.set_xlim(*zx); axi.set_ylim(*zy); axi.set_xticks([]); axi.set_yticks([])
    axi.set_facecolor("white"); axi.set_zorder(20)
    for sp in axi.spines.values(): sp.set_linewidth(0.6); sp.set_edgecolor("0.35")
    liga_zoom(ax, axi)


# ---------------- casos ----------------
a_neg, a_pos = -1.5, 1.5
t_neg, t_pos = limiares(a_neg), limiares(a_pos)
CASOS = [  # (arquivo, caso, alpha, beta, rótulo)
    ("V01_origem",  "origem",  0.0,   0.0,  r"$\alpha=\beta=0$"),
    ("V02_eixo_bp", "eixo_bp", 0.0,   2.0,  r"$\alpha=0,\ \beta>0$"),
    ("V03_R7",      "R7",      a_neg, 2.0,  r"$R_7$"),
    ("V04_eixo_an", "eixo_an", a_neg, 0.0,  r"$\alpha<0,\ \beta=0$"),
    ("V05_R8",      "R8",      a_neg, 0.5 * t_neg["b5"], r"$R_8$"),
    ("V06_beta5",   "beta5",   a_neg, t_neg["b5"], r"$\beta=\beta_5(\alpha)$"),
    ("V07_R9",      "R9",      a_neg, 0.5 * (t_neg["b3"] + t_neg["b5"]), r"$R_9$"),
    ("V08_beta3",   "beta3",   a_neg, t_neg["b3"], r"$\beta=\beta_3(\alpha)$"),
    ("V09_R1",      "R1",      a_neg, -5.5, r"$R_1$"),
    ("V10_eixo_bn", "eixo_bn", 0.0,   -1.0, r"$\alpha=0,\ \beta<0$"),
    ("V11_R2",      "R2",      a_pos, -0.5, r"$R_2$"),
    ("V12_eixo_ap", "eixo_ap", a_pos, 0.0,  r"$\alpha>0,\ \beta=0$"),
    ("V13_R3",      "R3",      a_pos, 0.5 * t_pos["b4"], r"$R_3$"),
    ("V14_beta4",   "beta4",   a_pos, t_pos["b4"], r"$\beta=\beta_4(\alpha)$"),
    ("V15_R4",      "R4",      a_pos, 0.5 * (t_pos["b4"] + t_pos["b2"]), r"$R_4$"),
    ("V16_beta2",   "beta2",   a_pos, t_pos["b2"], r"$\beta=\beta_2(\alpha)$"),
    ("V17_R5",      "R5",      a_pos, 0.5 * (t_pos["b2"] + t_pos["b1"]), r"$R_5$"),
    ("V18_beta1",   "beta1",   a_pos, t_pos["b1"], r"$\beta=\beta_1(\alpha)$"),
    ("V19_R6",      "R6",      a_pos, 1.6 * t_pos["b1"], r"$R_6$"),
]

# conferência com o Teorema 3.37: (gamma estáveis, instáveis, ciclo clássico)
ESPERADO = {"origem": (0, 0), "eixo_bp": (0, 0), "R7": (0, 0), "eixo_an": (0, 0), "R8": (0, 0),
            "beta5": (0, 0), "R9": (0, 0), "beta3": (0, 0), "R1": (1, 0), "eixo_bn": (1, 0),
            "R2": (1, 0), "eixo_ap": (1, 0), "R3": (1, 0), "beta4": (1, 0), "R4": (1, 0),
            "beta2": (1, 0), "R5": (1, 1), "R6": (0, 0)}
def conferir():
    assert 0 < t_pos["b4"] < t_pos["b2"] < t_pos["b1"] and t_neg["b3"] < t_neg["b5"] < 0
    for _, caso, a, b, _ in CASOS:
        if caso == "beta1": continue
        cyc = ciclos_costura(a, b)
        n = (sum(k == "estavel" for _, k in cyc), sum(k == "instavel" for _, k in cyc))
        assert n == ESPERADO[caso], (caso, n)
        if b > 0: ciclo_classico(b)                   # existe ciclo em Sigma^+
        if caso in ("R8", "beta5", "R9", "beta3"):
            x1 = desce(0.0, b)[2]
            ok = {"R8": a < x1 < 0, "beta5": abs(x1 - a) < 1e-9,
                  "R9": 2 * a < x1 < a, "beta3": abs(x1 - 2 * a) < 1e-9}[caso]
            assert ok, caso
        if caso in ("R3", "beta4", "R4"):
            y0 = a if caso == "beta4" else brentq(lambda y: desce(y, b)[1] ** 2 - 36, 1e-9, 2 * a - 1e-9)
            ok = {"R3": 0 < y0 < a, "beta4": abs(desce(a, b)[1] ** 2 - 36) < 1e-9, "R4": a < y0 < 2 * a}[caso]
            assert ok, caso
    print("Conferência dos 19 retratos: OK")

GRADES = [
    ["V02_eixo_bp", "V03_R7", "V04_eixo_an", "V05_R8", "V06_beta5", "V07_R9"],
    ["V08_beta3", "V09_R1", "V10_eixo_bn", "V11_R2", "V12_eixo_ap", "V13_R3"],
    ["V14_beta4", "V15_R4", "V16_beta2", "V17_R5", "V18_beta1", "V19_R6"],
]

if __name__ == "__main__":
    conferir()
    out = "figvi421"; os.makedirs(out, exist_ok=True)
    for f, caso, a, b, _ in CASOS:
        extra = {"x_sn": t_pos["x_sn"]} if caso == "beta1" else None
        salvar(os.path.join(out, f + ".pdf"), caso, a, b, "comprimida",
               TAM_Z0 if caso == "origem" else TAM_PAINEL, extra)
    print({k: round(v, 5) for k, v in {**t_neg, **t_pos}.items()})
