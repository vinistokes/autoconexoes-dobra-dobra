// ---------------------------------------------------------------------------
// Modelo geral do caso visível-invisível (VI), Seção 3.2.
// X tem dobra visível em 0 e um ciclo limite hiperbólico Gamma_0 tangente a Sigma em 0;
// Y tem dobra invisível em alpha, com involução rho_Y(x) = 2 alpha - x.
// Mapas na forma do Capítulo 3, com beta = q~_X - q_X:
//   P_X(v) = q~_X + ell v^2  (v >= 0, de Sigma à direita até T_X^-),
//   T_X^-(x) = q_X + k x^2   (x <= 0),
//   Delta(x) = P_X(rho_Y(x)) - T_X^-(x) = beta + ell (2 alpha - x)^2 - k x^2,
// com ell < 0, k < 0 e L = ell - k > 0. As curvas de bifurcação do modelo são exatamente
// os termos principais do teorema: beta1 = 4 k ell/L a^2, beta2 = -4 ell a^2,
// beta4 = -ell a^2, beta3 = 4 k a^2, beta5 = k a^2.
// ---------------------------------------------------------------------------
const ELL = -1, K = -2, LL = ELL - K;
const M = {
  A: 1, B: 4.5, start: [0.6, 1.0], ell: [0.85, 0.8], portraitRatio: 0.74,
  curves: [
    {id: '1', side: 1, f: al => 4 * K * ELL / LL * al * al},
    {id: '2', side: 1, f: al => -4 * ELL * al * al},
    {id: '4', side: 1, f: al => -ELL * al * al},
    {id: '3', side: -1, f: al => 4 * K * al * al},
    {id: '5', side: -1, f: al => K * al * al},
  ],
};
const C = id => M.curves.find(c => c.id === id).f;
M.region = (al, be) => {
  if (al > 0) {
    if (be > C('1')(al)) return 'R6';
    if (be > C('2')(al)) return 'R5';
    if (be > C('4')(al)) return 'R4';
    if (be > 0) return 'R3';
    return 'R2';
  }
  if (be > 0) return 'R7';
  if (be > C('5')(al)) return 'R8';
  if (be > C('3')(al)) return 'R9';
  return 'R1';
};
M.regionLabels = [
  {n: '1', at: [-0.3, al => -0.75 * M.B]},
  {n: '2', at: [0.55, al => -0.55 * M.B]},
  {n: '3', at: [0.9, al => 0.45 * C('4')(al)]},
  {n: '4', at: [0.9, al => 0.5 * (C('4')(al) + C('2')(al))]},
  {n: '5', at: [0.68, al => 0.5 * (C('2')(al) + Math.min(C('1')(al), M.B))]},
  {n: '6', at: [0.3, al => 0.6 * M.B]},
  {n: '7', at: [-0.5, al => 0.55 * M.B]},
  {n: '8', at: [-0.9, al => 0.45 * C('5')(al)]},
  {n: '9', at: [-0.62, al => 0.55 * (C('5')(al) + Math.max(C('3')(al), -M.B))]},
];
// zeros de Delta: x- < x+; são admissíveis os x < min(0, 2 alpha)
function zerosVI(al, be) {
  const A2 = LL, B2 = -4 * ELL * al, C2 = 4 * ELL * al * al + be, D = B2 * B2 - 4 * A2 * C2;
  if (D < -1e-12) return null;
  const s = Math.sqrt(Math.max(0, D));
  return {xm: (-B2 - s) / (2 * A2), xp: (-B2 + s) / (2 * A2)};
}

M.classify = (al, be) => {
  const it = [], cur = onCurve(al, be), eps = 1e-12;
  let where;
  if (al === 0 && be === 0) where = 'Origem: (&alpha;, &beta;) = (0, 0)';
  else if (cur) where = 'Sobre a curva &beta;<sub>' + cur + '</sub>';
  else if (al === 0) where = 'Semieixo &alpha; = 0, &beta;' + (be > 0 ? ' &gt; 0' : ' &lt; 0');
  else if (be === 0) where = 'Semieixo &beta; = 0, &alpha;' + (al > 0 ? ' &gt; 0' : ' &lt; 0');
  else where = 'Região R<sub>' + M.region(al, be).slice(1) + '</sub>';
  if (al === 0) it.push(['--fg', 'Dobra-dobra visível-invisível em (0, 0).']);
  else if (al > 0) it.push(['--fg', 'Dobra visível de <i>X</i> em (0, 0) e dobra invisível de <i>Y</i> em (&alpha;, 0); região de escape &Sigma;<sup>e</sup> = (0, &alpha;), sem pseudo-equilíbrios.']);
  else it.push(['--fg', 'Dobra visível de <i>X</i> em (0, 0) e dobra invisível de <i>Y</i> em (&alpha;, 0); região deslizante &Sigma;<sup>s</sup> = (&alpha;, 0), sem pseudo-equilíbrios.']);
  if (al === 0 && be === 0) { it.push(['--crit', '&Sigma;-policiclo &Gamma;<sub>0</sub> tangente a &Sigma; em (0, 0), estável (<i>L</i><sub>0</sub> &gt; 0).']); return {where, items: it}; }
  if (be > 0) it.push(['--crit', 'Ciclo limite hiperbólico estável em &Sigma;<sup>+</sup>.']);
  if (be === 0) it.push(['--crit', '&Sigma;-policiclo em &Sigma;<sup>+</sup> tangente a &Sigma; em (0, 0).']);
  const z = zerosVI(al, be), hi = Math.min(0, 2 * al);
  if (cur === '1') it.push(['--g3', 'Ciclo costurante semiestável &gamma;<sub>3</sub>: atrai as órbitas externas e repele as internas.']);
  else if (z) {
    if (z.xm < hi - eps) it.push(['--g1', 'Ciclo costurante hiperbólico estável &gamma;<sub>1</sub>.']);
    if (z.xp < hi - eps) it.push(['--g2', 'Ciclo costurante hiperbólico instável &gamma;<sub>2</sub>, interno a &gamma;<sub>1</sub>.']);
  }
  if (cur === '2') it.push(['--g2', '&Sigma;-policiclo crítico instável passando por (0, 0).']);
  if (cur === '3') it.push(['--sl', '&Sigma;-policiclo crítico estável passando por (0, 0).']);
  if (al > 0 && be > 0 && be < C('2')(al)) {
    if (cur === '4') it.push(['--g2', 'Ciclo de escape instável contendo (0, 0) e (&alpha;, 0).']);
    else if (be > C('4')(al)) it.push(['--g2', 'Ciclo de escape instável passando por (0, 0), que cruza &Sigma;<sup>c</sup> uma vez.']);
    else it.push(['--g2', 'Ciclo de escape instável passando por (0, 0), que escapa diretamente para &Sigma;<sup>+</sup>.']);
  }
  if (al < 0 && be < 0 && be > C('3')(al)) {
    if (cur === '5') it.push(['--sl', 'Ciclo deslizante estável contendo (0, 0) e (&alpha;, 0).']);
    else if (be < C('5')(al)) it.push(['--sl', 'Ciclo deslizante estável passando por (0, 0), que cruza &Sigma;<sup>c</sup> uma vez.']);
    else it.push(['--sl', 'Ciclo deslizante estável passando por (0, 0), que atinge &Sigma;<sup>s</sup> diretamente a partir de &Sigma;<sup>+</sup>.']);
  }
  if (!cur && be > 0 && (al === 0 || M.region(al, be) === 'R6' || M.region(al, be) === 'R7'))
    it.push(['--mut', 'Não há ciclos costurantes, deslizantes ou de escape.']);
  return {where, items: it};
};

M.portrait = (g, W, H, al, be) => {
  const fg = CV('--fg'), cs = {g1: CV('--g1'), g2: CV('--g2'), g3: CV('--g3'), crit: CV('--crit'), sl: CV('--sl')};
  const X0 = -2.85, X1 = 2.95, Y0 = -1.05, Y1 = 3.35;
  const s = Math.min(W / (X1 - X0), H / (Y1 - Y0)), ox = (W - s * (X1 - X0)) / 2, oy = (H - s * (Y1 - Y0)) / 2;
  const T = (x, y) => [ox + (x - X0) * s, oy + (Y1 - y) * s];
  const XS = x => 2.2 * Math.tanh(x / 2.0);
  const P = x => T(XS(x), 0);
  const lw = {orb: 1.1, cyc: 2.0, sl: 2.8};
  const R0 = 0.55, hb = be > 0 ? 0.4 * Math.tanh(be / 1.2) : 0, cy0 = R0 + hb;
  // curva polar em torno de O = (0, cy0), percorrida no sentido anti-horário (como o fluxo de X)
  const polar = (ph0, ph1, rf, n) => {
    const pts = [];
    for (let i = 0; i <= n; i++) { const t = i / n, ph = ph0 + (ph1 - ph0) * t, r = rf(t, ph); pts.push(T(r * Math.cos(ph), cy0 + r * Math.sin(ph))); }
    const segs = [];
    for (let i = 0; i < n; i++) { const A = pts[i], B = pts[i + 1]; segs.push([A, [A[0] + (B[0] - A[0]) / 3, A[1] + (B[1] - A[1]) / 3], [A[0] + 2 * (B[0] - A[0]) / 3, A[1] + 2 * (B[1] - A[1]) / 3], B]); }
    return segs;
  };
  // órbita de X que sai de Sigma em v >= 0 (à direita), dá a volta por cima e volta a Sigma em x <= 0
  const loop = (v, x) => {
    const ps = XS(v), pe = XS(x), rs = Math.hypot(ps, cy0), re = Math.hypot(pe, cy0);
    const f0 = Math.atan2(-cy0, ps), f1 = Math.atan2(-cy0, pe) + 2 * Math.PI;
    return polar(f0, f1, t => rs + (re - rs) * t, 90);
  };
  const herm = (A, dA, B, dB, k) => {
    const d = Math.hypot(B[0] - A[0], B[1] - A[1]) * (k || 0.42);
    const nA = Math.hypot(...dA) || 1, nB = Math.hypot(...dB) || 1;
    return [T(...A), T(A[0] + dA[0] / nA * d, A[1] + dA[1] / nA * d), T(B[0] - dB[0] / nB * d, B[1] - dB[1] / nB * d), T(...B)];
  };
  // arco de Y por baixo de Sigma, de x <= alpha até rho_Y(x) = 2 alpha - x
  const under = x => {
    const p = XS(x), q = XS(2 * al - x), w = q - p, D = 0.22 * w + 0.05;
    return [[T(p, 0), T(p + 0.22 * w, -1.33 * D), T(q - 0.22 * w, -1.33 * D), T(q, 0)]];
  };
  const circle = (cx, cy, r) => {
    const k = 0.5523 * r;
    return [[T(cx, cy - r), T(cx + k, cy - r), T(cx + r, cy - k), T(cx + r, cy)], [T(cx + r, cy), T(cx + r, cy + k), T(cx + k, cy + r), T(cx, cy + r)],
            [T(cx, cy + r), T(cx - k, cy + r), T(cx - r, cy + k), T(cx - r, cy)], [T(cx - r, cy), T(cx - r, cy - k), T(cx - k, cy - r), T(cx, cy - r)]];
  };
  // Sigma
  seg(g, T(X0 + 0.15, 0), T(X1 - 0.15, 0), fg, 1.5);
  lab(g, T(X1 - 0.2, 0)[0] - 4, T(0, 0)[1] - 8, 'Σ', '', '', 17, fg, {upright: 1, align: 'right'});
  lab(g, T(X0 + 0.15, 0)[0], T(0, Y1 - 0.3)[1], 'Σ', '', '+', 15, CV('--mut'), {upright: 1});
  lab(g, T(X0 + 0.15, 0)[0], T(0, Y0 + 0.15)[1], 'Σ', '', '−', 15, CV('--mut'), {upright: 1});
  const cur = onCurve(al, be), dc = {o: fg, a: fg};
  // região de escape / deslizante (desliza para a direita)
  if (al > 0) seg(g, P(0), P(al), CV('--se'), lw.sl, [0.55]);
  if (al < 0) seg(g, P(al), P(0), CV('--ss'), lw.sl, [0.55]);
  // Gamma (ciclo limite em Sigma+) ou Gamma_0 tangente
  if (be >= 0) {
    path(g, circle(0, cy0, R0), cs.crit, lw.cyc, [0.12, 0.62]);
    if (be === 0) dc.o = cs.crit;
  }
  // órbita instável da dobra visível, W^u(0)
  if (be < 0) {
    const x1 = -Math.sqrt(be / K);
    path(g, loop(0, x1), fg, lw.orb, [0.3, 0.75]);
    if (x1 < al && !(al < 0 && be > C('3')(al))) path(g, under(x1), fg, lw.orb, [0.5]);
  } else if (be > 0) {          // espirala para o ciclo limite
    path(g, polar(-Math.PI / 2, 2.6 * Math.PI, t => R0 + (cy0 - R0) * Math.exp(-2.2 * t), 140), fg, lw.orb, [0.12, 0.45]);
    // órbita estável da dobra, W^s(0): vem de v0 = sqrt(beta/(-ell)) e chega tangente a 0
    const v0 = Math.sqrt(be / -ELL);
    path(g, loop(v0, 0), fg, lw.orb, [0.3, 0.8]);
    // trecho anterior dessa órbita, por baixo de Sigma (arco de Y de 2 alpha - v0 até v0)
    if (v0 > al) path(g, under(2 * al - v0), fg, lw.orb, [0.5]);
  }
  // ciclos costurantes
  const cyc = (x, col, name, out) => {
    path(g, under(x), col, lw.cyc, [0.5]); const L = loop(2 * al - x, x); path(g, L, col, lw.cyc, [0.3, 0.8]);
    if (name) { const m = L[Math.round(L.length * (out ? 0.32 : 0.62))][3]; lab(g, m[0] + (out ? 8 : -8), m[1] - 4, GR.gamma, name, '', 16, col, {align: out ? 'left' : 'right'}); }
  };
  const z = zerosVI(al, be), hi = Math.min(0, 2 * al);
  if (!(al === 0 && be === 0)) {
    if (cur === '1') cyc(-2 * al, cs.g3, '3', true);
    else if (z) {
      if (z.xm < hi - 1e-12) cyc(z.xm, cs.g1, '1', true);
      if (z.xp < hi - 1e-12) cyc(z.xp, cs.g2, '2', false);
    }
    // escape (alpha > 0, 0 < beta < beta2)
    if (al > 0 && be > 0 && be <= C('2')(al)) {
      const v0 = Math.sqrt(be / -ELL), u = 2 * al - v0;
      path(g, loop(v0, 0), cs.g2, lw.cyc, [0.3, 0.8]); dc.o = cs.g2;
      if (v0 <= al) { seg(g, P(0), P(v0), cs.g2, lw.sl + 0.6, [0.6]); if (cur === '4') dc.a = cs.g2; }
      else { if (u > 0) seg(g, P(0), P(u), cs.g2, lw.sl + 0.6, [0.6]); path(g, under(u), cs.g2, lw.cyc, [0.5]); }
    }
    // deslize (alpha < 0, beta3 <= beta < 0)
    if (al < 0 && be < 0 && be >= C('3')(al)) {
      const x1 = -Math.sqrt(be / K), w = 2 * al - x1;
      path(g, loop(0, x1), cs.sl, lw.cyc, [0.3, 0.75]); dc.o = cs.sl;
      if (x1 >= al) { seg(g, P(x1), P(0), cs.sl, lw.sl + 0.6, [0.6]); if (cur === '5') dc.a = cs.sl; }
      else { path(g, under(x1), cs.sl, lw.cyc, [0.5]); if (w < 0) seg(g, P(w), P(0), cs.sl, lw.sl + 0.6, [0.6]); }
    }
  }
  if (al !== 0) { dot(g, P(al), dc.a); lab(g, P(al)[0], P(al)[1] + 21, GR.alpha, '', '', 16, fg, {align: 'center'}); }
  dot(g, P(0), dc.o);
  lab(g, P(0)[0] + (al < 0 ? 10 : -10), P(0)[1] + 20, '0', '', '', 16, fg, {upright: 1, align: 'center'});
};
M.info = `
<p>Modelo geral da Seção 3.2: com &rho;<sub><i>Y</i></sub>(<i>x</i>) = 2&alpha; &minus; <i>x</i>,</p>
<p class="f">&Delta;(<i>x</i>) = &beta; + &ell;(2&alpha; &minus; <i>x</i>)<sup>2</sup> &minus; <i>k</i><i>x</i><sup>2</sup>,</p>
<p>com &ell; = &minus;1 e <i>k</i> = &minus;2 (<i>L</i> = &ell; &minus; <i>k</i> = 1 &gt; 0). As curvas são</p>
<p class="f">&beta;<sub>1</sub> = 4<i>k</i>&ell;/<i>L</i> &alpha;<sup>2</sup>, &nbsp; &beta;<sub>2</sub> = &minus;4&ell;&alpha;<sup>2</sup>, &nbsp; &beta;<sub>4</sub> = &minus;&ell;&alpha;<sup>2</sup>,<br>&beta;<sub>3</sub> = 4<i>k</i>&alpha;<sup>2</sup>, &nbsp; &beta;<sub>5</sub> = <i>k</i>&alpha;<sup>2</sup>.</p>
<p class="n">O retrato é esquemático: as posições sobre &Sigma; vêm dos mapas de retorno, comprimidas para caber na tela.</p>`;
