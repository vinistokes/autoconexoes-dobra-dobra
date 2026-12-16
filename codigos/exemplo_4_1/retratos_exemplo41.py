# =====================================================================
# Retratos de fase numéricos do Exemplo 4.1 (Visível-Visível Tipo A)
# Família Z_{alpha,beta} = (X, Y_{alpha,beta}) de (4-3)
#
# Gera:
#   fig41/A_*.pdf   retratos com alpha <= 0 (e a origem)
#   fig41/B_*.pdf   retratos com alpha > 0
#   fig41/tab_retratos.tex   tabela com (alpha, beta) de cada retrato
#   fig41/tab_curvas.tex     tabela com beta_1,...,beta_5 nos alphas usados
#   fig41/figuras_41.tex     as duas figuras prontas para \input
#   fig41.zip                tudo isso compactado
#
# Convenção de cores (a mesma das figuras do Capítulo 3):
#   órbitas em preto; Gamma_0 e Sigma-policiclos críticos em vermelho;
#   gamma_1 verde; gamma_2 violeta; ciclo semiestável (beta_1) laranja;
#   ciclos deslizantes/de escape e conexões entre dobras em azul.
# =====================================================================
import os
import zipfile
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
from scipy.optimize import brentq, minimize_scalar

# ---------------------------------------------------------------------
# 0. ESTILO
# ---------------------------------------------------------------------
# Cada PDF já sai no tamanho final em que entra na dissertação
# (\textwidth = 15 cm), então no LaTeX ele é incluído sem reescala:
#   painéis das grades, dois por linha: largura 0.47\textwidth
#   retrato de Z_0, sozinho:            largura 0.62\textwidth
CM = 1 / 2.54
TAM_PAINEL = (0.47 * 15 * CM, 0.47 * 15 * CM * 0.70)
TAM_Z0 = (0.62 * 15 * CM, 0.62 * 15 * CM * 0.66)
MARGEM_IN = dict(esq=0.34, dir=0.06, baixo=0.23, cima=0.06)   # sem os rótulos x e y

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.serif": ["cmr10", "DejaVu Serif"],
    "axes.formatter.use_mathtext": True,
    "font.size": 9.0,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,
    "pdf.fonttype": 42,
})

# Cores com os mesmos nomes do xcolor/TikZ (mude aqui se precisar)
COR = {
    "orbita":  "#000000",    # black
    "fundo":   "#000000",    # trajetórias de fundo (finas e translúcidas)
    "Gamma0":  "#ff0000",    # red    : Gamma_0 e Sigma-policiclos críticos
    "gamma1":  "#008000",    # green  : gamma_1
    "gamma2":  "#800080",    # violet : gamma_2
    "semi":    "#ff8000",    # orange : ciclo semiestável em beta_1
    "conexao": "#0000ff",    # blue   : ciclos deslizantes/escape e conexões
    "deslize": "#008C9B",    # ciano  : região deslizante Sigma^s (corDeslize no TikZ)
    "escape":  "#D23C96",    # rosa   : região de escape Sigma^e (corEscape no TikZ)
}

def cor_sigma(alpha):
    """Cor do segmento entre as dobras: Sigma^s se alpha < 0, Sigma^e se alpha > 0."""
    return COR["deslize"] if alpha < 0 else COR["escape"]
LW_FUNDO = 0.45
ALPHA_FUNDO = 0.45
LW_ORB = 0.95
LW_CICLO = 1.6
LW_SIGMA = 0.85
LW_DESLIZE = 1.9


# Números com vírgula decimal

def liga_zoom(ax, axi, cor="0.35", lw=0.6):
    """Moldura da regiao ampliada e ligacao dos 4 vertices aos vertices correspondentes da lupa."""
    from matplotlib.patches import ConnectionPatch
    (x0, x1), (y0, y1) = axi.get_xlim(), axi.get_ylim()
    ax.indicate_inset((x0, y0, x1 - x0, y1 - y0), edgecolor=cor, linewidth=lw, alpha=1.0)
    for (xd, yd), (xa, ya) in (((x0, y0), (0, 0)), ((x1, y0), (1, 0)), ((x0, y1), (0, 1)), ((x1, y1), (1, 1))):
        cp = ConnectionPatch(xyA=(xd, yd), coordsA=ax.transData, xyB=(xa, ya), coordsB=axi.transAxes,
                             color=cor, linewidth=lw, zorder=4.5)
        ax.add_artist(cp)    # atrás da lupa: o trecho que vai aos cantos de trás fica escondido pela caixa

def _virgula(v, pos=None):
    if abs(v) < 1e-12:
        return r"$0$"
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return "$" + s.replace("-", "-").replace(".", "{,}") + "$"

FMT = FuncFormatter(_virgula)

def num_tex(v, casas):
    s = f"{v:.{casas}f}".replace(".", "{,}")
    return s

# ---------------------------------------------------------------------
# 1. CAMPOS, INTEGRAIS PRIMEIRAS E MAPAS DE RETORNO (Seção 4.1)
# ---------------------------------------------------------------------
def X_field(x, y):
    return 1.0 - y, x - 8.0 * x**3

def Y_field(x, y, alpha, beta):
    return -1.0 - y, (x - alpha) * (1.0 + alpha - 2.0 * beta - 3.0 * x)

def H_X(x, y):
    return y - 0.5 * y**2 - 0.5 * x**2 + 2.0 * x**4

def P_Y(x, alpha, beta):
    return (x**3 - 0.5 * (1.0 + 4.0 * alpha - 2.0 * beta) * x**2
            + alpha * (1.0 + alpha - 2.0 * beta) * x)

def H_Y(x, y, alpha, beta):
    return P_Y(x, alpha, beta) - 0.5 * y**2 - y

def y_plus(x, x0):
    """Órbita de X por (x0, 0), ramo em Sigma^+."""
    A = x**2 * (1.0 - 4.0 * x**2) - x0**2 * (1.0 - 4.0 * x0**2)
    val = 1.0 - A
    out = np.full_like(x, np.nan, dtype=float)
    mask = (A >= -1e-10) & (val >= 0.0)
    out[mask] = 1.0 - np.sqrt(np.maximum(val[mask], 0.0))
    return out

def y_minus(x, x0, alpha, beta):
    """Órbita de Y por (x0, 0), ramo em Sigma^-."""
    B = 2.0 * (P_Y(x0, alpha, beta) - P_Y(x, alpha, beta))
    val = 1.0 - B
    out = np.full_like(x, np.nan, dtype=float)
    mask = (B >= -1e-10) & (val >= 0.0)
    out[mask] = -1.0 + np.sqrt(np.maximum(val[mask], 0.0))
    return out

def pi_plus(x0):                                   # (4-4)
    return 0.5 * np.sqrt(np.maximum(1.0 - 4.0 * x0**2, 0.0))

def pi_minus(x0, alpha, beta):                     # (4-5)
    c = 0.5 + 2.0 * alpha - beta
    b = x0 - c
    d = x0**2 - c * x0 + alpha * (1.0 + alpha - 2.0 * beta)
    disc = b**2 - 4.0 * d
    if disc < -1e-12:
        return np.nan
    return 0.5 * (-b + np.sqrt(max(disc, 0.0)))

def find_pseudo_eq(alpha, beta):
    if abs(alpha) < 1e-10:
        return None
    a, b = min(0.0, alpha), max(0.0, alpha)
    f = lambda x: (x - 8.0 * x**3) + (x - alpha) * (1.0 + alpha - 2.0 * beta - 3.0 * x)
    return brentq(f, a, b)

def find_crossing_cycles(alpha, beta, skip_fold_tol=6e-4):
    x_min = max(0.0, alpha) + skip_fold_tol
    x_max = min(1.0 / (2.0 * np.sqrt(2.0)), (1.0 + alpha - 2.0 * beta) / 3.0) - 2e-4
    if x_max <= x_min:
        return []
    delta = lambda x: pi_plus(x) - pi_minus(x, alpha, beta)
    grid = np.linspace(x_min, x_max, 1500)
    vals = np.array([delta(x) for x in grid])
    cycles = []
    for i in range(len(grid) - 1):
        if np.isnan(vals[i]) or np.isnan(vals[i + 1]):
            continue
        if vals[i] * vals[i + 1] < 0:
            root = brentq(delta, grid[i], grid[i + 1])
            eps = 1e-6
            slope = (delta(root + eps) - delta(root - eps)) / (2 * eps)
            # x0 maior = órbita mais interna; Delta' > 0 => ciclo estável
            cycles.append((root, "estavel" if slope > 0 else "instavel"))
    return cycles

def bifurcation_thresholds(alpha):
    if alpha < 0:
        b3 = -2.0 * alpha**2 / (1.0 - 4.0 * alpha)                 # (4-14)
        def f5(b):
            pu = find_pseudo_eq(alpha, b)
            return P_Y(pu, alpha, b) - P_Y(0.5, alpha, b)
        b5 = brentq(f5, b3 + 1e-9, -1e-9)
        return {"b3": b3, "b5": b5}
    elif alpha > 0:
        b2 = 0.5 * (1.0 - np.sqrt(1.0 - 4.0 * alpha**2))            # (4-13)
        def f4(b):
            ps = find_pseudo_eq(alpha, b)
            return pi_plus(ps) - (0.5 - b)
        b4 = brentq(f4, 1e-9, b2 - 1e-9)

        def min_delta(b):
            x_max = min(1.0 / (2.0 * np.sqrt(2.0)), (1.0 + alpha - 2.0 * b) / 3.0) - 2e-4
            res = minimize_scalar(lambda x: pi_plus(x) - pi_minus(x, alpha, b),
                                  bounds=(alpha, x_max), method="bounded")
            return res.fun
        b1 = brentq(min_delta, b2 + 1e-9, 0.04)
        x_max = min(1.0 / (2.0 * np.sqrt(2.0)), (1.0 + alpha - 2.0 * b1) / 3.0) - 2e-4
        x_sn = minimize_scalar(lambda x: pi_plus(x) - pi_minus(x, alpha, b1),
                               bounds=(alpha, x_max), method="bounded").x
        return {"b1": b1, "b2": b2, "b4": b4, "x_sn": x_sn}
    return {}

# ---------------------------------------------------------------------
# 2. SETAS
# ---------------------------------------------------------------------
def seta(ax, p0, p1, cor, escala=5.0, lw=0.6, alpha=1.0, zorder=8):
    ax.annotate("", xy=p1, xytext=p0, zorder=zorder,
                arrowprops=dict(arrowstyle="-|>", color=cor, lw=lw, alpha=alpha,
                                mutation_scale=escala, shrinkA=0, shrinkB=0))

def seta_curva(ax, x_arr, y_arr, cor, direcao=+1, frac=0.5, escala=8.0, zorder=8):
    mask = ~np.isnan(y_arr)
    xv, yv = x_arr[mask], y_arr[mask]
    if len(xv) < 4:
        return
    idx = max(1, min(len(xv) - 2, int(len(xv) * frac)))
    st = 1 if direcao > 0 else -1
    seta(ax, (xv[idx], yv[idx]), (xv[idx + st], yv[idx + st]), cor,
         escala=escala, lw=0.6, zorder=zorder)

_AZUL = []   # trechos de Sigma percorridos pela conexão/ciclo azul no retrato atual
_PSETA = {"p": None, "w": None, "wpt": None}   # p^u/p^s, largura em dados e em pontos do eixo atual
GAP_SETA = 0.03   # folga entre a seta e p (fração da largura do eixo), igual para p^u e p^s
def seta_sigma(ax, xa, xb, direcao, cor, escala=7.0, zorder=9):
    xm = 0.5 * (xa + xb)
    p, w, wpt = _PSETA["p"], _PSETA["w"], _PSETA["wpt"]
    if p is not None and w is not None and (abs(xb - p) < 1e-12 or abs(xa - p) < 1e-12):
        lado = -1 if abs(xb - p) < 1e-12 else +1          # trecho à esquerda ou à direita de p
        sai = (direcao == lado)                            # seta aponta para longe de p (p^u)
        L = 0.6 * escala / wpt * w                        # comprimento da cabeça da seta, em dados
        xm = p + lado * (GAP_SETA * w + (L if sai else 0.0))
    if any(min(u, v) - 1e-12 <= xm <= max(u, v) + 1e-12 for u, v in _AZUL):
        cor, zorder = COR["conexao"], 9.5
    d = 1e-4 * direcao
    seta(ax, (xm - d, 0.0), (xm + d, 0.0), cor, escala=escala, lw=0.6, zorder=zorder)

_REG = {"ax": None, "curvas": []}   # órbitas destacadas do retrato atual

def curva(ax, x, y, cor, lw, zorder):
    if cor == COR["conexao"]:
        zorder = max(zorder, 8)        # azul sempre por cima das órbitas pretas
    ax.plot(x, y, color=cor, lw=lw, zorder=zorder, solid_capstyle="round")
    if ax is _REG["ax"]:
        _REG["curvas"].append((np.asarray(x, float), np.asarray(y, float)))


# ---------------------------------------------------------------------
# TRAJETÓRIAS DE FUNDO QUE COBREM O RETRATO
# ---------------------------------------------------------------------
# Em vez de níveis igualmente espaçados da integral primeira (que deixam
# buracos onde o gradiente é grande), escolhemos as curvas de nível uma a
# uma: a cada passo entra a que cobre o maior trecho ainda vazio do retrato.
# Distâncias medidas em polegadas no papel.
SEP_FUNDO = 0.10       # espaçamento desejado entre trajetórias (pol.)
SOBRA_MIN = 0.09       # para quando nenhuma curva cobre mais que isso (pol.)
EIXO_IN = [1.0, 1.0]   # tamanho da área do gráfico, ajustado em salvar()

def _pontos_papel(x, y, xlim, ylim, passo):
    """Reamostra uma polilinha em coordenadas de papel, com espaçamento ~passo."""
    sx = EIXO_IN[0] / (xlim[1] - xlim[0])
    sy = EIXO_IN[1] / (ylim[1] - ylim[0])
    m = ~(np.isnan(x) | np.isnan(y))
    u, v = x[m] * sx, y[m] * sy
    if len(u) < 2:
        return np.empty((0, 2))
    d = np.concatenate([[0], np.cumsum(np.hypot(np.diff(u), np.diff(v)))])
    t = np.arange(0, d[-1] + 1e-12, passo)
    return np.column_stack([np.interp(t, d, u), np.interp(t, d, v)])

def fundo(ax, alpha, beta, xlim, ylim):
    from contourpy import contour_generator
    from scipy.spatial import cKDTree
    passo = SEP_FUNDO / 5
    xg = np.linspace(xlim[0], xlim[1], 300)

    # obstáculos: órbitas destacadas, Sigma e as bordas da janela
    obst = [_pontos_papel(x, y, xlim, ylim, passo) for x, y in _REG["curvas"]]
    xs = np.linspace(*xlim, 200)
    obst.append(_pontos_papel(xs, 0 * xs, xlim, ylim, passo))
    obst.append(_pontos_papel(xs, 0 * xs + ylim[0], xlim, ylim, passo))
    obst.append(_pontos_papel(xs, 0 * xs + ylim[1], xlim, ylim, passo))
    ys = np.linspace(*ylim, 200)
    obst.append(_pontos_papel(0 * ys + xlim[1], ys, xlim, ylim, passo))
    obst = np.vstack([o for o in obst if len(o)])

    metades = [
        (np.linspace(0.0, ylim[1], 200), lambda X, Y: H_X(X, Y), X_field),
        (np.linspace(ylim[0], 0.0, 200), lambda X, Y: H_Y(X, Y, alpha, beta),
         lambda x, y: Y_field(x, y, alpha, beta)),
    ]
    for yg, H, campo in metades:
        Xg, Yg = np.meshgrid(xg, yg)
        Z = H(Xg, Yg)
        gen = contour_generator(Xg, Yg, Z)
        niveis = np.linspace(Z.min(), Z.max(), 500)[1:-1]
        cand = []
        for lv in niveis:
            linhas = [l for l in gen.lines(lv) if len(l) >= 2]
            pts = [_pontos_papel(l[:, 0], l[:, 1], xlim, ylim, passo) for l in linhas]
            pts = [q for q in pts if len(q)]
            if pts:
                cand.append((lv, linhas, np.vstack(pts)))
        # distância de cada ponto candidato à curva aceita mais próxima
        arv = cKDTree(obst)
        dist = [arv.query(c[2])[0] for c in cand]
        escolhidas = []
        while cand:
            # trecho ainda vazio de cada candidata, desde que ela não encoste
            # em nada ao longo de boa parte do caminho
            ganho = []
            for (lv, _, P), d in zip(cand, dist):
                perto = np.mean(d < 0.45 * SEP_FUNDO)
                ganho.append(-1 if perto > 0.25 else passo * np.sum(d > SEP_FUNDO))
            k = int(np.argmax(ganho))
            if ganho[k] < SOBRA_MIN:
                break
            lv, linhas, P = cand.pop(k)
            dist.pop(k)
            escolhidas.append(linhas)
            arv = cKDTree(P)
            dist = [np.minimum(d, arv.query(c[2])[0]) for c, d in zip(cand, dist)]
        for linhas in escolhidas:
            for l in linhas:
                ax.plot(l[:, 0], l[:, 1], color=COR["fundo"], lw=LW_FUNDO,
                        alpha=ALPHA_FUNDO, zorder=1)
                seta_fundo(ax, l, campo, xlim, ylim)

def seta_fundo(ax, seg, field_fn, xlim, ylim):
    dx, dy = xlim[1] - xlim[0], ylim[1] - ylim[0]
    xs, ys = seg[:, 0], seg[:, 1]
    if len(xs) < 6:
        return
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xs) / dx, np.diff(ys) / dy))])
    if s[-1] < 0.25:
        return
    # procura, a partir do meio, um ponto longe de Sigma e das bordas
    ordem = sorted(range(1, len(xs) - 1), key=lambda i: abs(s[i] - 0.5 * s[-1]))
    for idx in ordem:
        if abs(ys[idx]) > 0.06 * dy and xlim[0] + 0.04 * dx < xs[idx] < xlim[1] - 0.16 * dx:
            break
    else:
        return
    u, v = field_fn(xs[idx], ys[idx])
    tx, ty = xs[idx + 1] - xs[idx - 1], ys[idx + 1] - ys[idx - 1]
    if tx * u + ty * v >= 0:
        p0, p1 = (xs[idx - 1], ys[idx - 1]), (xs[idx + 1], ys[idx + 1])
    else:
        p0, p1 = (xs[idx + 1], ys[idx + 1]), (xs[idx - 1], ys[idx - 1])
    seta(ax, p0, p1, COR["fundo"], escala=5.5, lw=0.5, alpha=ALPHA_FUNDO + 0.2, zorder=2)

# ---------------------------------------------------------------------
# 3. UM RETRATO
# ---------------------------------------------------------------------
JANELA = {
    "neg": dict(xlim=(-0.21, 0.57), ylim=(-0.056, 0.041)),
    "pos": dict(xlim=(-0.07, 0.54), ylim=(-0.032, 0.041)),
}
ZOOM = ("R4", "beta4", "R3")                     # lupa_v2 (já aprovadas)
ZOOM_GERAL = ("R7", "eixo_alpha_neg", "beta5", "beta3", "R1",
              "R8", "R9", "R2", "eixo_alpha_pos",  # lupa_v3: copia as curvas do retrato
              "beta2", "R5", "beta1", "R6")

def estruturas(cid, alpha, beta):
    """Decide a cor de cada órbita notável, seguindo o Capítulo 3."""
    C = COR
    e = {"X0": C["orbita"], "Ya": C["orbita"], "ponto0": C["orbita"],
         "pontoA": C["orbita"], "pontoP": C["orbita"]}
    if cid in ("origem", "beta3"):
        e["X0"] = e["ponto0"] = C["Gamma0"]
    if cid in ("origem", "beta2"):
        e["Ya"] = e["pontoA"] = C["Gamma0"]
    if cid in ("R9", "beta5", "R8", "eixo_alpha_neg", "eixo_alpha_pos", "R3"):
        e["X0"] = e["ponto0"] = C["conexao"]
    if cid in ("R3", "beta4", "R4", "eixo_alpha_neg", "eixo_alpha_pos"):
        e["Ya"] = e["pontoA"] = C["conexao"]
    if cid == "R8":                    # a conexão chega a alpha deslizando por Sigma
        e["pontoA"] = C["conexao"]
    if cid == "R3":
        e["X0"] = C["orbita"]          # em R3 o azul sai de x_e, não de 0
    if cid in ("beta5", "beta4"):
        e["pontoP"] = C["conexao"]
    return e

def desenha_retrato(ax, cid, alpha, beta, janela, extra=None, inset=True):
    extra = extra or {}
    xlim, ylim = JANELA[janela]["xlim"], JANELA[janela]["ylim"]
    q_X, q_Y = 0.5, 0.5 - beta
    p_eq = find_pseudo_eq(alpha, beta)
    est = estruturas(cid, alpha, beta)
    cycles = [] if cid == "beta1" else find_crossing_cycles(alpha, beta)
    _REG["ax"], _REG["curvas"] = ax, []
    _AZUL.clear()
    _PSETA["p"] = p_eq if abs(alpha) > 1e-10 else None
    _PSETA["w"], _PSETA["wpt"] = xlim[1] - xlim[0], EIXO_IN[0] * 72
    if cid in ("R9", "R8"):
        _xr = pi_minus(q_X, alpha, beta); _AZUL.append((_xr, 0.0) if cid == "R9" else (alpha, _xr))
    if cid in ("R4", "R3"):
        _xe = pi_plus(q_Y); _AZUL.append((_xe, alpha) if cid == "R4" else (0.0, _xe))

    # 2) Sigma e região de deslize (alpha<0) ou de escape (alpha>0)
    ax.axhline(0.0, color="black", lw=LW_SIGMA, zorder=3)
    if abs(alpha) > 1e-10:
        a0, a1 = min(0.0, alpha), max(0.0, alpha)
        ax.plot([a0, a1], [0, 0], color=cor_sigma(alpha), lw=LW_DESLIZE, zorder=4,
                solid_capstyle="butt")
        sgn = +1 if alpha < 0 else -1      # deslize: sai de p^u; escape: vai para p^s
        seta_sigma(ax, a0, p_eq, -sgn, cor_sigma(alpha))
        seta_sigma(ax, p_eq, a1, +sgn, cor_sigma(alpha))

    # 3) órbitas pelas dobras (os dois ramos de cada uma)
    xa = np.linspace(0.0, q_X, 500)
    ya = y_plus(xa, 0.0)
    lw = LW_CICLO if est["X0"] != COR["orbita"] else LW_ORB
    curva(ax, xa, ya, est["X0"], lw, 6)
    seta_curva(ax, xa, ya, est["X0"], +1, 0.45)
    xb = np.linspace(xlim[0], 0.0, 200)
    curva(ax, xb, y_plus(xb, 0.0), COR["orbita"], LW_ORB, 5)

    xa = np.linspace(alpha, q_Y, 500)
    ya = y_minus(xa, alpha, alpha, beta)
    lw = LW_CICLO if est["Ya"] != COR["orbita"] else LW_ORB
    curva(ax, xa, ya, est["Ya"], lw, 6)
    seta_curva(ax, xa, ya, est["Ya"], -1, 0.45)
    xb = np.linspace(xlim[0], alpha, 200)
    curva(ax, xb, y_minus(xb, alpha, alpha, beta), COR["orbita"], LW_ORB, 5)

    # 4) arcos que fecham ciclos deslizantes/de escape e conexões
    x_e = None
    if cid in ("beta3", "R9", "beta5", "R8"):
        x_ret = 0.0 if cid == "beta3" else pi_minus(q_X, alpha, beta)
        cor = COR["Gamma0"] if cid == "beta3" else COR["conexao"]
        xc = np.linspace(x_ret, q_X, 500)
        yc = y_minus(xc, q_X, alpha, beta)
        curva(ax, xc, yc, cor, LW_CICLO, 7)
        seta_curva(ax, xc, yc, cor, -1, 0.55)
        if cid == "R9":     # desliza de x_ret até a dobra (0,0)
            ax.plot([x_ret, 0.0], [0, 0], color=cor, lw=LW_DESLIZE, zorder=8,
                    solid_capstyle="butt")
        if cid == "R8":     # desliza de x_ret até a dobra (alpha,0)
            ax.plot([alpha, x_ret], [0, 0], color=cor, lw=LW_DESLIZE, zorder=8,
                    solid_capstyle="butt")
    elif cid in ("beta2", "R4", "beta4", "R3"):
        x_e = alpha if cid == "beta2" else pi_plus(q_Y)
        cor = COR["Gamma0"] if cid == "beta2" else COR["conexao"]
        xc = np.linspace(x_e, q_Y, 500)
        yc = y_plus(xc, x_e)
        curva(ax, xc, yc, cor, LW_CICLO, 7)
        seta_curva(ax, xc, yc, cor, +1, 0.40)
        if cid == "R4":     # desliza da dobra (alpha,0) até x_e
            ax.plot([x_e, alpha], [0, 0], color=cor, lw=LW_DESLIZE, zorder=8,
                    solid_capstyle="butt")
        if cid == "R3":     # desliza da dobra (0,0) até x_e
            ax.plot([0.0, x_e], [0, 0], color=cor, lw=LW_DESLIZE, zorder=8,
                    solid_capstyle="butt")

    # 5) ciclos costurantes
    if cid == "beta1":
        lista = [(extra["x_sn"], "semi")]
    else:
        lista = [(x0, "gamma1" if k == "estavel" else "gamma2") for x0, k in cycles]
    for x0_c, nome in lista:
        cor = COR[nome]
        xc = np.linspace(x0_c, pi_plus(x0_c), 500)
        yp_, ym_ = y_plus(xc, x0_c), y_minus(xc, x0_c, alpha, beta)
        curva(ax, xc, yp_, cor, LW_CICLO, 7)
        curva(ax, xc, ym_, cor, LW_CICLO, 7)
        seta_curva(ax, xc, yp_, cor, +1, 0.5)
        seta_curva(ax, xc, ym_, cor, -1, 0.5)

    # 6) pontos (0, alpha e o pseudo-equilíbrio)
    ax.plot(0.0, 0.0, "o", color=est["ponto0"], ms=3.4, mew=0, zorder=10)
    if abs(alpha) > 1e-10:
        ax.plot(alpha, 0.0, "o", color=est["pontoA"], ms=3.4, mew=0, zorder=10)
        cheio = alpha > 0 or cid == "beta5"   # em beta5 a conexão termina em p^u: ponto azul
        ax.plot(p_eq, 0.0, "o", ms=3.4, mew=0.6, zorder=11, color=est["pontoP"],
                mfc=est["pontoP"] if cheio else "white")

    # 7) trajetórias de fundo, escolhidas para cobrir todo o retrato
    fundo(ax, alpha, beta, xlim, ylim)

    # 8) lupa sobre [0, alpha] onde as órbitas quase coincidem
    if inset and (cid in ZOOM or cid in ZOOM_GERAL):
        lupa_v4(ax, cid, alpha, beta)   # lupa ampliada, setas de Sigma longe das órbitas

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.xaxis.set_major_formatter(FMT)
    ax.yaxis.set_major_formatter(FMT)

def lupa(ax, cid, alpha, beta, x_e, est):
    axi = ax.inset_axes([0.025, 0.035, 0.46, 0.36])
    zx = (-0.006, alpha + 0.030)
    zy = (-0.0010, 0.0024)
    p_eq = find_pseudo_eq(alpha, beta)
    axi.axhline(0.0, color="black", lw=LW_SIGMA, zorder=2)
    axi.plot([0.0, alpha], [0, 0], color=cor_sigma(alpha), lw=LW_DESLIZE, zorder=3,
             solid_capstyle="butt")
    seta_sigma(axi, 0.0, p_eq, +1, cor_sigma(alpha), escala=5.0)
    seta_sigma(axi, p_eq, alpha, -1, cor_sigma(alpha), escala=5.0)
    if cid == "R4":
        axi.plot([x_e, alpha], [0, 0], color=COR["conexao"], lw=LW_DESLIZE, zorder=4,
                 solid_capstyle="butt")
    if cid == "R3":
        axi.plot([0.0, x_e], [0, 0], color=COR["conexao"], lw=LW_DESLIZE, zorder=4,
                 solid_capstyle="butt")
    x1 = np.linspace(zx[0], zx[1], 300)
    x1p = x1[x1 >= 0]
    curva(axi, x1p, y_plus(x1p, 0.0), est["X0"], LW_ORB, 5)
    x1n = x1[x1 <= 0]
    curva(axi, x1n, y_plus(x1n, 0.0), COR["orbita"], LW_ORB, 5)
    x2 = np.linspace(x_e, zx[1], 300)
    curva(axi, x2, y_plus(x2, x_e), COR["conexao"], LW_CICLO, 6)
    x3 = np.linspace(alpha, zx[1], 300)
    curva(axi, x3, y_minus(x3, alpha, alpha, beta), est["Ya"], LW_CICLO, 6)
    x4 = np.linspace(zx[0], alpha, 300)
    curva(axi, x4, y_minus(x4, alpha, alpha, beta), COR["orbita"], LW_ORB, 5)
    axi.plot(0.0, 0.0, "o", color=est["ponto0"], ms=3.0, mew=0, zorder=9)
    axi.plot(alpha, 0.0, "o", color=est["pontoA"], ms=3.0, mew=0, zorder=9)
    axi.plot(p_eq, 0.0, "o", color=est["pontoP"], ms=3.0, mew=0, zorder=10)
    axi.set_xlim(*zx)
    axi.set_ylim(*zy)
    axi.set_xticks([])
    axi.set_yticks([])
    axi.set_facecolor("white")
    axi.set_zorder(20)
    for sp in axi.spines.values():
        sp.set_linewidth(0.5)

def lupa_v2(ax, cid, alpha, beta, x_e, est):
    """Lupa maior sobre o segmento entre as dobras, com fundo, setas e moldura indicada."""
    axi = ax.inset_axes([0.02, 0.025, 0.50, 0.355])
    zx = (-0.008, alpha + 0.018)
    _PSETA["w"], _PSETA["wpt"] = zx[1] - zx[0], 0.50 * EIXO_IN[0] * 72
    zy = (-0.0007, 0.0013)
    p_eq = find_pseudo_eq(alpha, beta)
    # trajetórias de fundo dentro da lupa
    xg = np.linspace(*zx, 200)
    for H, y0, y1 in ((lambda X, Y: H_X(X, Y), 0.0, zy[1]),
                      (lambda X, Y: H_Y(X, Y, alpha, beta), zy[0], 0.0)):
        Xg, Yg = np.meshgrid(xg, np.linspace(y0, y1, 120)); Z = H(Xg, Yg)
        axi.contour(Xg, Yg, Z, levels=np.linspace(Z.min(), Z.max(), 9)[1:-1], colors=COR["fundo"],
                    linewidths=LW_FUNDO, linestyles="solid", alpha=ALPHA_FUNDO, zorder=1)
    axi.axhline(0.0, color="black", lw=LW_SIGMA, zorder=2)
    axi.plot([0.0, alpha], [0, 0], color=cor_sigma(alpha), lw=LW_DESLIZE + 0.6, zorder=3, solid_capstyle="butt")
    _p_salvo, _PSETA["p"] = _PSETA["p"], None   # na lupa, seta no meio de cada trecho
    seta_sigma(axi, 0.0, p_eq, +1, cor_sigma(alpha), escala=7.0)
    seta_sigma(axi, p_eq, alpha, -1, cor_sigma(alpha), escala=7.0)
    _PSETA["p"] = _p_salvo
    if cid == "R4":
        axi.plot([x_e, alpha], [0, 0], color=COR["conexao"], lw=LW_DESLIZE + 0.6, zorder=8, solid_capstyle="butt")
    if cid == "R3":
        axi.plot([0.0, x_e], [0, 0], color=COR["conexao"], lw=LW_DESLIZE + 0.6, zorder=8, solid_capstyle="butt")
    x1 = np.linspace(0.0, zx[1], 300); y1 = y_plus(x1, 0.0)
    axi.plot(x1, y1, color=est["X0"], lw=LW_ORB, zorder=5); seta_curva(axi, x1, y1, est["X0"], +1, 0.75, escala=7)
    x1n = np.linspace(zx[0], 0.0, 100); axi.plot(x1n, y_plus(x1n, 0.0), color=COR["orbita"], lw=LW_ORB, zorder=5)
    x2 = np.linspace(x_e, zx[1], 300); y2 = y_plus(x2, x_e)
    axi.plot(x2, y2, color=COR["conexao"], lw=LW_CICLO, zorder=8); seta_curva(axi, x2, y2, COR["conexao"], +1, 0.6, escala=7)
    x3 = np.linspace(alpha, zx[1], 300); y3 = y_minus(x3, alpha, alpha, beta)
    axi.plot(x3, y3, color=est["Ya"], lw=LW_CICLO if est["Ya"] != COR["orbita"] else LW_ORB, zorder=6)
    seta_curva(axi, x3, y3, est["Ya"], -1, 0.6, escala=7)
    x4 = np.linspace(zx[0], alpha, 300); y4 = y_minus(x4, alpha, alpha, beta)
    axi.plot(x4, y4, color=COR["orbita"], lw=LW_ORB, zorder=5); seta_curva(axi, x4, y4, COR["orbita"], -1, 0.4, escala=7)
    axi.plot(0.0, 0.0, "o", color=est["ponto0"], ms=3.6, mew=0, zorder=9)
    axi.plot(alpha, 0.0, "o", color=est["pontoA"], ms=3.6, mew=0, zorder=9)
    axi.plot(p_eq, 0.0, "o", color=est["pontoP"], ms=3.6, mew=0, zorder=10)
    if cid in ("R3", "R4"):
        axi.plot(x_e, 0.0, "o", color=COR["conexao"], ms=3.0, mew=0, zorder=10)
    axi.set_xlim(*zx); axi.set_ylim(*zy)
    axi.set_xticks([]); axi.set_yticks([])
    axi.set_facecolor("white"); axi.set_zorder(20)
    for sp in axi.spines.values():
        sp.set_linewidth(0.6); sp.set_edgecolor("0.35")
    liga_zoom(ax, axi)


def lupa_v3(ax, cid, alpha, beta):
    """Lupa sobre o segmento entre as dobras, copiando as curvas já desenhadas no retrato.
    alpha > 0: mesma caixa e mesma escala da lupa_v2 (R3, R4, beta4).
    alpha < 0: caixa no canto inferior esquerdo, sobre o segmento [alpha, 0]."""
    if alpha > 0:
        caixa = [0.02, 0.025, 0.50, 0.355]
        zx, zy = (-0.008, alpha + 0.018), (-0.0007, 0.0013)
    else:
        caixa = [0.018, 0.025, 0.34, 0.36]
        zx, zy = (alpha - 0.012, 0.014), (-0.0042, 0.0042)
    axi = ax.inset_axes(caixa)
    p_eq = find_pseudo_eq(alpha, beta)
    _PSETA["w"], _PSETA["wpt"] = zx[1] - zx[0], caixa[2] * EIXO_IN[0] * 72
    # fundo: curvas de nível das integrais primeiras dentro da lupa
    xg = np.linspace(*zx, 240)
    for H, y0, y1 in ((lambda X, Y: H_X(X, Y), 0.0, zy[1]),
                      (lambda X, Y: H_Y(X, Y, alpha, beta), zy[0], 0.0)):
        Xg, Yg = np.meshgrid(xg, np.linspace(y0, y1, 140)); Z = H(Xg, Yg)
        axi.contour(Xg, Yg, Z, levels=np.linspace(Z.min(), Z.max(), 9)[1:-1], colors=COR["fundo"],
                    linewidths=LW_FUNDO, linestyles="solid", alpha=ALPHA_FUNDO, zorder=1)
    # curvas do retrato (zorder >= 3), recalculadas com mais pontos dentro da lupa
    for ln in ax.get_lines():
        z = ln.get_zorder()
        if z < 3:
            continue
        x = np.asarray(ln.get_xdata(), float); y = np.asarray(ln.get_ydata(), float)
        mk = ln.get_marker()
        if mk not in (None, "None", "", " "):
            axi.plot(x, y, "o", ms=3.6, mew=ln.get_markeredgewidth(), color=ln.get_color(),
                     mfc=ln.get_markerfacecolor(), zorder=z)
            continue
        if len(x) == 2 and x[0] == 0 and x[1] == 1:          # Sigma (axhline)
            axi.axhline(0.0, color="black", lw=LW_SIGMA, zorder=2)
            continue
        if len(x) == 2:                                      # trechos sobre Sigma
            axi.plot(x, y, color=ln.get_color(), lw=ln.get_linewidth() + 0.6, zorder=z,
                     solid_capstyle="butt")
            continue
        # interpola no intervalo visível para a curva ficar lisa na ampliação
        m = ~np.isnan(y)
        if m.sum() < 4:
            continue
        xv, yv = x[m], y[m]
        ordem = np.argsort(xv); xv, yv = xv[ordem], yv[ordem]
        lo, hi = max(xv[0], zx[0]), min(xv[-1], zx[1])
        if hi <= lo:
            continue
        xf = np.linspace(lo, hi, 600); yf = np.interp(xf, xv, yv)
        dentro = (yf > zy[0]) & (yf < zy[1])
        if dentro.sum() < 10:
            continue
        axi.plot(xf, yf, color=ln.get_color(), lw=ln.get_linewidth(), zorder=z,
                 solid_capstyle="round")
        # seta no maior trecho visível, orientada pelo campo
        idx = np.where(dentro)[0]
        bl = max(np.split(idx, np.where(np.diff(idx) > 1)[0] + 1), key=len)
        if len(bl) < 40 or np.max(np.abs(yf[bl])) < 0.12 * (zy[1] - zy[0]):
            continue
        i = bl[int(0.55 * len(bl))]
        u, v = X_field(xf[i], yf[i]) if yf[i] > 0 else Y_field(xf[i], yf[i], alpha, beta)
        st = +1 if (xf[i + 1] - xf[i]) * u + (yf[i + 1] - yf[i]) * v >= 0 else -1
        seta(axi, (xf[i], yf[i]), (xf[i + st], yf[i + st]), ln.get_color(), escala=7.0, lw=0.6, zorder=9)
    # setas sobre Sigma, no mesmo sentido do retrato
    a0, a1 = min(0.0, alpha), max(0.0, alpha)
    sgn = +1 if alpha < 0 else -1
    # (maiores que no retrato, para aparecerem sobre o traço grosso do segmento)
    _p_salvo, _PSETA["p"] = _PSETA["p"], None   # na lupa, seta no meio de cada trecho
    seta_sigma(axi, a0, p_eq, -sgn, cor_sigma(alpha), escala=10.0)
    seta_sigma(axi, p_eq, a1, +sgn, cor_sigma(alpha), escala=10.0)
    _PSETA["p"] = _p_salvo
    axi.set_xlim(*zx); axi.set_ylim(*zy)
    axi.set_xticks([]); axi.set_yticks([])
    axi.set_facecolor("white"); axi.set_zorder(20)
    for sp in axi.spines.values():
        sp.set_linewidth(0.6); sp.set_edgecolor("0.35")
    liga_zoom(ax, axi)



def lupa_v4(ax, cid, alpha, beta):
    """Lupa ampliada (teste, alpha > 0, beta = 0): [0, alpha] ocupa quase toda a largura, sem fundo."""
    if alpha > 0:
        caixa = [0.02, 0.03, 0.58, 0.35]
        zx, zy = (-0.012, alpha + 0.012), (-0.0009, 0.0012)   # retângulo de origem comparável ao dos casos alpha < 0
    else:
        caixa = [0.018, 0.025, 0.38, 0.38]
        zx, zy = (alpha - 0.010, 0.010), (-0.0032, 0.0032)
    axi = ax.inset_axes(caixa)
    _curvas_lupa = []
    p_eq = find_pseudo_eq(alpha, beta)
    _PSETA["w"], _PSETA["wpt"] = zx[1] - zx[0], caixa[2] * EIXO_IN[0] * 72
    # fundo: curvas de nível das integrais primeiras dentro da lupa
    xg = np.linspace(*zx, 240)
    for H, y0, y1 in ((lambda X, Y: H_X(X, Y), 0.0, zy[1]),
                      (lambda X, Y: H_Y(X, Y, alpha, beta), zy[0], 0.0)):
        Xg, Yg = np.meshgrid(xg, np.linspace(y0, y1, 140)); Z = H(Xg, Yg)
        axi.contour(Xg, Yg, Z, levels=np.linspace(Z.min(), Z.max(), 9)[1:-1], colors=COR["fundo"],
                    linewidths=LW_FUNDO, linestyles="solid", alpha=ALPHA_FUNDO, zorder=1)
    # curvas do retrato (zorder >= 3), recalculadas com mais pontos dentro da lupa
    for ln in ax.get_lines():
        z = ln.get_zorder()
        if z < 3:
            continue
        x = np.asarray(ln.get_xdata(), float); y = np.asarray(ln.get_ydata(), float)
        mk = ln.get_marker()
        if mk not in (None, "None", "", " "):
            axi.plot(x, y, "o", ms=3.6, mew=ln.get_markeredgewidth(), color=ln.get_color(),
                     mfc=ln.get_markerfacecolor(), zorder=z)
            continue
        if len(x) == 2 and x[0] == 0 and x[1] == 1:          # Sigma (axhline)
            axi.axhline(0.0, color="black", lw=LW_SIGMA, zorder=2)
            continue
        if len(x) == 2:                                      # trechos sobre Sigma
            axi.plot(x, y, color=ln.get_color(), lw=ln.get_linewidth() + 0.6, zorder=z,
                     solid_capstyle="butt")
            continue
        # interpola no intervalo visível para a curva ficar lisa na ampliação
        m = ~np.isnan(y)
        if m.sum() < 4:
            continue
        xv, yv = x[m], y[m]
        ordem = np.argsort(xv); xv, yv = xv[ordem], yv[ordem]
        lo, hi = max(xv[0], zx[0]), min(xv[-1], zx[1])
        if hi <= lo:
            continue
        xf = np.linspace(lo, hi, 600); yf = np.interp(xf, xv, yv)
        dentro = (yf > zy[0]) & (yf < zy[1])
        if dentro.sum() < 10:
            continue
        axi.plot(xf, yf, color=ln.get_color(), lw=ln.get_linewidth(), zorder=z,
                 solid_capstyle="round")
        _curvas_lupa.append((xf, yf))
        # seta no maior trecho visível, orientada pelo campo
        idx = np.where(dentro)[0]
        bl = max(np.split(idx, np.where(np.diff(idx) > 1)[0] + 1), key=len)
        if len(bl) < 40 or np.max(np.abs(yf[bl])) < 0.12 * (zy[1] - zy[0]):
            continue
        i = bl[int(0.5 * len(bl))]
        u, v = X_field(xf[i], yf[i]) if yf[i] > 0 else Y_field(xf[i], yf[i], alpha, beta)
        st = +1 if (xf[i + 1] - xf[i]) * u + (yf[i + 1] - yf[i]) * v >= 0 else -1
        seta(axi, (xf[i], yf[i]), (xf[i + st], yf[i + st]), ln.get_color(), escala=7.0, lw=0.6, zorder=9)
    # setas sobre Sigma, no mesmo sentido do retrato
    a0, a1 = min(0.0, alpha), max(0.0, alpha)
    sgn = +1 if alpha < 0 else -1
    # (maiores que no retrato, para aparecerem sobre o traço grosso do segmento)
    _p_salvo, _PSETA["p"] = _PSETA["p"], None   # na lupa, seta no meio de cada trecho
    def _folga(xc):   # distância vertical (em fração da altura da lupa) da curva mais próxima de Sigma em xc
        d = 1.0
        for xs, ys in _curvas_lupa:
            if xs[0] <= xc <= xs[-1]:
                d = min(d, abs(np.interp(xc, xs, ys)) / (zy[1] - zy[0]))
        return d
    for lo, hi, dr in ((a0, p_eq, -sgn), (p_eq, a1, +sgn)):
        cand = np.linspace(lo + 0.25 * (hi - lo), hi - 0.25 * (hi - lo), 41)
        meio = 0.5 * (lo + hi)
        livres = [c for c in cand if _folga(c) >= 0.10]   # pontos em que nenhuma órbita encosta na seta
        # no meio do trecho, salvo se lá a seta encostar numa órbita: então o ponto livre mais próximo do meio
        xc = min(livres, key=lambda c: abs(c - meio)) if livres else max(cand, key=_folga)
        h = 0.5 * min(xc - lo, hi - xc)
        seta_sigma(axi, xc - h, xc + h, dr, cor_sigma(alpha), escala=10.0)
    _PSETA["p"] = _p_salvo
    axi.set_xlim(*zx); axi.set_ylim(*zy)
    axi.set_xticks([]); axi.set_yticks([])
    axi.set_facecolor("white"); axi.set_zorder(20)
    for sp in axi.spines.values():
        sp.set_linewidth(0.6); sp.set_edgecolor("0.35")
    liga_zoom(ax, axi)


# ---------------------------------------------------------------------
# 4. CASOS
# ---------------------------------------------------------------------
a_neg = -0.16   # alpha < 0 (valor ilustrativo, escolhido pela separação visual)
a_pos = 0.048   # alpha > 0
t_neg = bifurcation_thresholds(a_neg)
t_pos = bifurcation_thresholds(a_pos)

# (arquivo, id, alpha, beta, rótulo da subfigura, figura, extra)
# Figura A: origem e semiplano alpha <= 0, no sentido anti-horário a partir de beta > 0
# Figura B: semiplano alpha > 0, no sentido anti-horário a partir de beta < 0
CASOS = [
    ("A01_origem",  "origem",         0.0,   0.0,                             r"$\alpha=\beta=0$",            "A", {}),
    ("A02_eixo_bp", "eixo_beta_pos",  0.0,   0.025,                           r"$\alpha=0,\ \beta>0$",        "A", {}),
    ("A03_R7",      "R7",             a_neg, 0.032,                           r"$R_7$",                       "A", {}),
    ("A04_eixo_an", "eixo_alpha_neg", a_neg, 0.0,                             r"$\alpha<0,\ \beta=0$",        "A", {}),
    ("A05_R8",      "R8",             a_neg, 0.5 * t_neg["b5"],               r"$R_8$",                       "A", {}),
    ("A06_beta5",   "beta5",          a_neg, t_neg["b5"],                     r"$\beta=\beta_5(\alpha)$",     "A", {}),
    ("A07_R9",      "R9",             a_neg, 0.5 * (t_neg["b3"] + t_neg["b5"]), r"$R_9$",                    "A", {}),
    ("A08_beta3",   "beta3",          a_neg, t_neg["b3"],                     r"$\beta=\beta_3(\alpha)$",     "A", {}),
    ("A09_R1",      "R1",             a_neg, -0.055,                          r"$R_1$",                       "A", {}),
    ("A10_eixo_bn", "eixo_beta_neg",  0.0,   -0.015,                          r"$\alpha=0,\ \beta<0$",        "A", {}),
    ("B01_R2",      "R2",             a_pos, -0.004,                          r"$R_2$",                       "B", {}),
    ("B02_eixo_ap", "eixo_alpha_pos", a_pos, 0.0,                             r"$\alpha>0,\ \beta=0$",        "B", {}),
    ("B03_R3",      "R3",             a_pos, 0.5 * t_pos["b4"],               r"$R_3$",                       "B", {}),
    ("B04_beta4",   "beta4",          a_pos, t_pos["b4"],                     r"$\beta=\beta_4(\alpha)$",     "B", {}),
    ("B05_R4",      "R4",             a_pos, 0.5 * (t_pos["b4"] + t_pos["b2"]), r"$R_4$",                    "B", {}),
    ("B06_beta2",   "beta2",          a_pos, t_pos["b2"],                     r"$\beta=\beta_2(\alpha)$",     "B", {}),
    ("B07_R5",      "R5",             a_pos, 0.5 * (t_pos["b2"] + t_pos["b1"]), r"$R_5$",                    "B", {}),
    ("B08_beta1",   "beta1",          a_pos, t_pos["b1"],                     r"$\beta=\beta_1(\alpha)$",     "B", {"x_sn": t_pos["x_sn"]}),
    ("B09_R6",      "R6",             a_pos, 0.025,                           r"$R_6$",                       "B", {}),
]

# ---------------------------------------------------------------------
# 5. CONFERÊNCIA: cada retrato tem a estrutura prevista no Capítulo 3
# ---------------------------------------------------------------------
ESPERADO = {   # (ciclos estáveis, ciclos instáveis) fora da dobra
    "origem": (0, 0), "eixo_beta_pos": (0, 0), "R7": (0, 0), "eixo_alpha_neg": (0, 0),
    "R8": (0, 0), "beta5": (0, 0), "R9": (0, 0), "beta3": (0, 0), "R1": (1, 0),
    "eixo_beta_neg": (1, 0), "R2": (1, 0), "eixo_alpha_pos": (1, 0), "R3": (1, 0),
    "beta4": (1, 0), "R4": (1, 0), "beta2": (1, 0), "R5": (1, 1), "R6": (0, 0),
}
for _, cid, a, b, _, _, extra in CASOS:
    if cid == "beta1":
        continue
    cyc = find_crossing_cycles(a, b)
    n = (sum(k == "estavel" for _, k in cyc), sum(k == "instavel" for _, k in cyc))
    assert n == ESPERADO[cid], (cid, n)
    if cid in ("R5",):   # gamma_2 (instável) fica por fora de gamma_1
        xs = dict((k, x) for x, k in cyc)
        assert xs["instavel"] < xs["estavel"]
    q_X, q_Y, p = 0.5, 0.5 - b, find_pseudo_eq(a, b)
    if cid in ("R9", "beta5", "R8"):
        xr = pi_minus(q_X, a, b)
        assert {"R9": p < xr < 0, "beta5": abs(xr - p) < 1e-8, "R8": a < xr < p}[cid], cid
    if cid in ("R4", "beta4", "R3"):
        xe = pi_plus(q_Y)
        assert {"R4": p < xe < a, "beta4": abs(xe - p) < 1e-8, "R3": 0 < xe < p}[cid], cid
assert 0 < t_pos["b4"] < t_pos["b2"] < t_pos["b1"] and t_neg["b3"] < t_neg["b5"] < 0
print("Conferência dos 19 retratos: OK")

# ---------------------------------------------------------------------
# 6. PDFs
# ---------------------------------------------------------------------
out_dir = "fig41"
os.makedirs(out_dir, exist_ok=True)
def salvar(fname, cid, a, b, janela, extra, tam):
    W, H = tam
    m = MARGEM_IN
    EIXO_IN[0], EIXO_IN[1] = W - m["esq"] - m["dir"], H - m["baixo"] - m["cima"]
    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(left=m["esq"] / W, right=1 - m["dir"] / W,
                        bottom=m["baixo"] / H, top=1 - m["cima"] / H)
    desenha_retrato(ax, cid, a, b, janela, extra)
    fig.savefig(os.path.join(out_dir, f"{fname}.pdf"))
    plt.close(fig)

for fname, cid, a, b, _, fig_id, extra in CASOS:
    tam = TAM_Z0 if cid == "origem" else TAM_PAINEL
    salvar(fname, cid, a, b, "neg" if fig_id == "A" else "pos", extra, tam)

# ---------------------------------------------------------------------
# 7. TABELAS EM LaTeX
# ---------------------------------------------------------------------
def regiao_tex(cid, rotulo):
    return rotulo

linhas = []
for fname, cid, a, b, rot, fig_id, _ in CASOS:
    linhas.append(f"{regiao_tex(cid, rot)} & ${num_tex(a, 3)}$ & ${num_tex(b, 6)}$ \\\\")
with open(os.path.join(out_dir, "tab_retratos.tex"), "w") as f:
    f.write("% Gerado por retratos_exemplo41.py\n")
    f.write("\\begin{tabular}{ccc}\n\\hline\n")
    f.write("Retrato & $\\alpha$ & $\\beta$ \\\\\n\\hline\n")
    for i, l in enumerate(linhas):
        f.write(l + "\n")
        if i == 9:
            f.write("\\hline\n")
    f.write("\\hline\n\\end{tabular}\n")

curvas = [
    (r"$\beta_1(\alpha)$", t_pos["b1"], 2.0, a_pos, r"$2\alpha^2$"),
    (r"$\beta_2(\alpha)$", t_pos["b2"], 1.0, a_pos, r"$\alpha^2$"),
    (r"$\beta_4(\alpha)$", t_pos["b4"], 0.25, a_pos, r"$\tfrac14\alpha^2$"),
    (r"$\beta_3(\alpha)$", t_neg["b3"], -2.0, a_neg, r"$-2\alpha^2$"),
    (r"$\beta_5(\alpha)$", t_neg["b5"], -0.5, a_neg, r"$-\tfrac12\alpha^2$"),
]
with open(os.path.join(out_dir, "tab_curvas.tex"), "w") as f:
    f.write("% Gerado por retratos_exemplo41.py\n")
    f.write("\\begin{tabular}{ccccc}\n\\hline\n")
    f.write("Curva & $\\alpha$ & Valor numérico & Termo principal & Valor do termo principal \\\\\n\\hline\n")
    for nome, val, c, a, expr in curvas:
        f.write(f"{nome} & ${num_tex(a, 3)}$ & ${num_tex(val, 6)}$ & {expr} & ${num_tex(c * a * a, 6)}$ \\\\\n")
    f.write("\\hline\n\\end{tabular}\n")

# ---------------------------------------------------------------------
# 8. FIGURAS EM LaTeX (pacote subfigure, que a classe inf-ufg já carrega)
# ---------------------------------------------------------------------
# Z_0 sozinho e três grades 2 x 3 que percorrem o diagrama de bifurcação no
# sentido anti-horário, a partir do semieixo alpha = 0, beta > 0.
GRADES = [
    ["A02_eixo_bp", "A03_R7", "A04_eixo_an", "A05_R8", "A06_beta5", "A07_R9"],
    ["A08_beta3", "A09_R1", "A10_eixo_bn", "B01_R2", "B02_eixo_ap", "B03_R3"],
    ["B04_beta4", "B05_R4", "B06_beta2", "B07_R5", "B08_beta1", "B09_R6"],
]
CAPTIONS = [
    "Retratos de fase de $Z_{\\alpha,\\beta}$ calculados numericamente, do semieixo "
    "$\\alpha=0$, $\\beta>0$ até a região $R_9$, com $\\alpha=-0{,}16$ fora do eixo. "
    "As órbitas estão em preto e os ciclos deslizantes e as conexões entre as dobras "
    "e o pseudo-equilíbrio $p^u$, em azul. Em $R_8$ e $R_9$, o detalhe amplia o segmento "
    "entre as dobras.",
    "Retratos de fase de $Z_{\\alpha,\\beta}$ calculados numericamente, da curva "
    "$\\beta_3$ até a região $R_3$, com $\\alpha=-0{,}16$ ou $\\alpha=0{,}048$ fora do eixo. "
    "O $\\Sigma$-policiclo crítico está em vermelho, $\\gamma_1$ em verde, e as conexões, "
    "em azul. Em $R_2$, no semieixo $\\alpha>0$, $\\beta=0$ e em $R_3$, o detalhe amplia "
    "o segmento entre as dobras.",
    "Retratos de fase de $Z_{\\alpha,\\beta}$ calculados numericamente, da curva "
    "$\\beta_4$ até a região $R_6$, com $\\alpha=0{,}048$. O $\\Sigma$-policiclo crítico "
    "está em vermelho, $\\gamma_1$ em verde, $\\gamma_2$ em violeta, o ciclo semiestável "
    "em laranja, e o ciclo de escape e as conexões, em azul. Em todos os retratos, "
    "o detalhe amplia o segmento entre as dobras.",
]
ROT = {c[0]: c[4] for c in CASOS}

with open(os.path.join(out_dir, "figuras_41.tex"), "w") as f:
    f.write("% Gerado por retratos_exemplo41.py; os PDFs vão em fig/ex41/\n")
    for k, (grade, cap) in enumerate(zip(GRADES, CAPTIONS), 1):
        f.write("\\begin{figure}[p]\n    \\centering\n")
        for i, fname in enumerate(grade):
            f.write(f"    \\subfigure[{ROT[fname]}]{{\\includegraphics{{fig/ex41/{fname}.pdf}}}}")
            f.write("\\hfill\n" if i % 2 == 0 else "\n\n")
        f.write(f"    \\caption{{{cap}}}\n    \\label{{fig:ex41-{k}}}\n\\end{{figure}}\n\n")

zip_path = "fig41.zip"
with zipfile.ZipFile(zip_path, "w") as zf:
    for f in sorted(os.listdir(out_dir)):
        zf.write(os.path.join(out_dir, f), arcname=f)
print(f"Pronto: {len(CASOS)} PDFs e 3 arquivos .tex em {out_dir}/, compactados em {zip_path}.")

try:                                   # no Colab, baixa o zip automaticamente
    from google.colab import files
    files.download(zip_path)
except ImportError:
    pass
