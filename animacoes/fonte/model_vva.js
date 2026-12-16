// ---------------------------------------------------------------------------
// Modelo geral do caso visível-visível do tipo A (VV-A).
// Mapas de retorno na forma do Capítulo 3:
//   P_X(x) = q_X + ell x^2,   P_Y(x) = q_Y + k (x - alpha)^2,   beta = q_X - q_Y,
//   Delta(x) = P_X(x) - P_Y(x) = beta + ell x^2 - k (x - alpha)^2,
// com ell < 0, k < 0 e L = ell - k > 0 (policiclo estável). O pseudo-equilíbrio
// entre as dobras fica em p = theta*alpha, 0 < theta < 1.
// As curvas de bifurcação deste modelo são exatamente os termos principais do teorema:
//   beta1 = k ell/L a^2, beta2 = -ell a^2, beta3 = k a^2,
//   beta4 = -ell theta^2 a^2, beta5 = k (1-theta)^2 a^2.
// ---------------------------------------------------------------------------
const ELL = -1, K = -2, LL = ELL - K, TH = 0.45;
const M = {
  A: 1, B: 1.6, start: [0.6, 0.2], ell: [0.85, 0.8], portraitRatio: 0.42,
  curves: [
    {id: '1', side: 1, f: al => K * ELL / LL * al * al},
    {id: '2', side: 1, f: al => -ELL * al * al},
    {id: '4', side: 1, f: al => -ELL * TH * TH * al * al},
    {id: '3', side: -1, f: al => K * al * al},
    {id: '5', side: -1, f: al => K * (1 - TH) * (1 - TH) * al * al},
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
  {n: '5', at: [0.78, al => 0.5 * (C('2')(al) + Math.min(C('1')(al), M.B))]},
  {n: '6', at: [0.3, al => 0.6 * M.B]},
  {n: '7', at: [-0.5, al => 0.55 * M.B]},
  {n: '8', at: [-0.9, al => 0.45 * C('5')(al)]},
  {n: '9', at: [-0.82, al => 0.55 * (C('5')(al) + C('3')(al))]},
];

// zeros de Delta admissíveis (x >= max(0, alpha)); devolve {xm, xp} (x- < x+) ou null
function zerosVVA(al, be) {
  const A2 = LL, B2 = 2 * K * al, C2 = be - K * al * al, D = B2 * B2 - 4 * A2 * C2;
  if (D < -1e-12) return null;
  const s = Math.sqrt(Math.max(0, D));
  return {xm: (-B2 - s) / (2 * A2), xp: (-B2 + s) / (2 * A2), D};
}
const PX_ = (x, be) => be / 2 + ELL * x * x;           // P_X(x) - q, com q_X = beta/2
const PYinv = (u, al, be) => al + Math.sqrt(Math.max(0, (u + be / 2) / K));  // P_Y(x) = u, x >= alpha

// ---------- estado (Teorema do caso VV-A) ----------
M.classify = (al, be) => {
  const it = [], eps = 1e-12, cur = onCurve(al, be);
  let where;
  if (al === 0 && be === 0) where = 'Origem: (&alpha;, &beta;) = (0, 0)';
  else if (cur) where = 'Sobre a curva &beta;<sub>' + cur + '</sub>';
  else if (al === 0) where = 'Semieixo &alpha; = 0, &beta;' + (be > 0 ? ' &gt; 0' : ' &lt; 0');
  else if (be === 0) where = 'Semieixo &beta; = 0, &alpha;' + (al > 0 ? ' &gt; 0' : ' &lt; 0');
  else where = 'Região R<sub>' + M.region(al, be).slice(1) + '</sub>';
  if (al === 0) it.push(['--fg', 'Dobra-dobra visível-visível em (0, 0).']);
  else if (al > 0) it.push(['--fg', 'Dobra visível de <i>X</i> em (0, 0) e de <i>Y</i> em (&alpha;, 0); região de escape &Sigma;<sup>e</sup> = (0, &alpha;) com um pseudo-equilíbrio estável <i>p</i><sup>s</sup>.']);
  else it.push(['--fg', 'Dobra visível de <i>X</i> em (0, 0) e de <i>Y</i> em (&alpha;, 0); região deslizante &Sigma;<sup>s</sup> = (&alpha;, 0) com um pseudo-equilíbrio instável <i>p</i><sup>u</sup>.']);
  if (al === 0 && be === 0) { it.push(['--crit', '&Sigma;-policiclo &Gamma;<sub>0</sub> pela dobra-dobra (estável, <i>L</i><sub>0</sub> &gt; 0).']); return {where, items: it}; }
  const z = zerosVVA(al, be), lo = Math.max(0, al);
  if (cur === '1') it.push(['--g3', 'Ciclo costurante semiestável &gamma;<sub>3</sub>: atrai as órbitas internas e repele as externas.']);
  else if (z) {
    if (z.xp > lo + eps) it.push(['--g1', 'Ciclo costurante hiperbólico estável &gamma;<sub>1</sub>.']);
    if (z.xm > lo + eps) it.push(['--g2', 'Ciclo costurante hiperbólico instável &gamma;<sub>2</sub>, externo a &gamma;<sub>1</sub>.']);
  }
  if (cur === '2') it.push(['--crit', '&Sigma;-policiclo crítico instável passando pela dobra (&alpha;, 0).']);
  if (cur === '3') it.push(['--crit', '&Sigma;-policiclo crítico estável passando por (0, 0).']);
  if (al > 0 && be > 0 && be < C('2')(al)) {
    if (cur === '4') it.push(['--sl', 'Trajetória heteroclínica de (<i>p</i><sup>s</sup>, 0) à dobra (&alpha;, 0).']);
    else if (be > C('4')(al)) it.push(['--sl', 'Ciclo de escape instável, com segmento em &Sigma;<sup>e</sup>, passando por (&alpha;, 0).']);
    else it.push(['--sl', 'Conexão deslizante entre (0, 0) e (&alpha;, 0), com segmento em &Sigma;<sup>e</sup>.']);
  }
  if (al < 0 && be < 0 && be > C('3')(al)) {
    if (cur === '5') it.push(['--sl', 'Trajetória heteroclínica de (0, 0) a (<i>p</i><sup>u</sup>, 0).']);
    else if (be < C('5')(al)) it.push(['--sl', 'Ciclo deslizante estável, com segmento em &Sigma;<sup>s</sup>, passando por (0, 0).']);
    else it.push(['--sl', 'Conexão deslizante entre (0, 0) e (&alpha;, 0), com segmento em &Sigma;<sup>s</sup>.']);
  }
  if (be === 0 && al !== 0) it.push(['--sl', 'Conexão regular entre (0, 0) e (&alpha;, 0): <i>q<sub>X</sub></i> = <i>q<sub>Y</sub></i>.']);
  if (it.length === 1) it.push(['--mut', 'Não há ciclos nem conexões entre as singularidades.']);
  return {where, items: it};
};

// ---------- retrato de fase ----------
M.portrait = (g, W, H, al, be) => {
  const fg = CV('--fg'), cs = {g1: CV('--g1'), g2: CV('--g2'), g3: CV('--g3'), crit: CV('--crit'), sl: CV('--sl')};
  const X0 = -2.4, X1 = 7.6, Y0 = -1.6, Y1 = 2.2;
  const s = Math.min(W / (X1 - X0), H / (Y1 - Y0)), ox = (W - s * (X1 - X0)) / 2, oy = (H - s * (Y1 - Y0)) / 2;
  const T = (x, y) => [ox + (x - X0) * s, oy + (Y1 - y) * s];
  const XS = x => 3.0 * Math.tanh(x / 1.4);            // posição de um ponto de Sigma perto das dobras
  const RS = v => 6.0 + 1.5 * Math.tanh(v / 2.2);       // posição de chegada perto de q
  // arcos no formato das figuras (Béziers em gota). Cada arco é guardado como uma lista de pontos
  // (s, y) e só é desenhado no fim: antes disso, um arco cujo intervalo [p, r] está contido no de outro
  // é rebaixado onde for preciso para ficar por dentro dele, de modo que as órbitas nunca se cruzam.
  const bez = (A, B, Cc, D, n) => { const o = []; for (let i = 0; i <= n; i++) o.push(bz(i / n, A, B, Cc, D)); return o; };
  const up = (x, v) => {                                // arco de X de (x,0) até (RS(v),0)
    const p = XS(x), r = RS(v), d = r - p, sl = 0.45 * Math.tanh((p - XS(0)) / 1.2);
    return {kind: 'u', p, r, pts: bez([p, 0], [p + 0.32 * d, 0.32 * d * sl], [r - 0.1 * d, 0.5 * d], [r, 0], 70)};
  };
  const dn = (v, x) => {                                // arco de Y de (RS(v),0) até (x,0)
    const p = XS(x), r = RS(v), d = r - p, sl = 0.45 * Math.tanh((p - XS(al)) / 1.2);
    return {kind: 'd', p, r, pts: bez([r, 0], [r - 0.1 * d, -0.36 * d], [p + 0.32 * d, -0.32 * d * sl], [p, 0], 70)};
  };
  const queue = [];
  const path = (g2, obj, col, lw2, marks) => {
    if (obj && obj.kind) queue.push({obj, col, lw: lw2, marks}); else window.path(g2, obj, col, lw2, marks);
  };
  const yAt = (pts, s) => {                             // y do arco na abscissa s (interpolação linear)
    for (let i = 1; i < pts.length; i++) {
      const a0 = pts[i - 1], a1 = pts[i];
      if ((s - a0[0]) * (s - a1[0]) <= 0) { const t = a1[0] === a0[0] ? 0 : (s - a0[0]) / (a1[0] - a0[0]); return a0[1] + t * (a1[1] - a0[1]); }
    }
    return 0;
  };
  const flush = () => {
    const arcs = queue.map(q => q.obj);
    const uniq = [];
    for (const A of arcs) if (!uniq.some(B => B.kind === A.kind && Math.abs(B.p - A.p) < 1e-9 && Math.abs(B.r - A.r) < 1e-9)) uniq.push(A);
    uniq.sort((A, B) => (B.r - B.p) - (A.r - A.p));
    const done = [];
    for (const A of uniq) {
      for (const B of done) {
        if (B.kind !== A.kind || B.p > A.p + 1e-9 || B.r < A.r - 1e-9) continue;
        // fator de redução em cada ponto, suavizado (mínimo numa janela e depois média) para não criar bicos
        const f = A.pts.map(pt => { const yb = Math.abs(yAt(B.pts, pt[0])), ya = Math.abs(pt[1]); return ya > 0.9 * yb ? (ya > 1e-12 ? 0.9 * yb / ya : 1) : 1; });
        const R = 7, n = f.length, fm = f.map((_, i) => { let v = 1; for (let j = Math.max(0, i - R); j <= Math.min(n - 1, i + R); j++) v = Math.min(v, f[j]); return v; });
        const fs = fm.map((_, i) => { let s = 0, c = 0; for (let j = Math.max(0, i - R); j <= Math.min(n - 1, i + R); j++) { s += fm[j]; c++; } return s / c; });
        A.pts.forEach((pt, i) => { pt[1] *= fs[i]; });
      }
      done.push(A);
    }
    for (const q of queue) {
      const A = uniq.find(B => B.kind === q.obj.kind && Math.abs(B.p - q.obj.p) < 1e-9 && Math.abs(B.r - q.obj.r) < 1e-9);
      const pts = A.pts.map(pt => T(pt[0], pt[1])), segs = [];
      for (let i = 1; i < pts.length; i++) { const P0 = pts[i - 1], P1 = pts[i]; segs.push([P0, [P0[0] + (P1[0] - P0[0]) / 3, P0[1] + (P1[1] - P0[1]) / 3], [P0[0] + 2 * (P1[0] - P0[0]) / 3, P0[1] + 2 * (P1[1] - P0[1]) / 3], P1]); }
      window.path(g, segs, q.col, q.lw, q.marks);
      if (q.name) { const m = pts[Math.round(pts.length * 0.62)]; lab(g, m[0] + 4, m[1] - 6, GR.gamma, q.name, '', 16, q.col); }
    }
  };
  const P = x => T(XS(x), 0);
  const lw = {orb: 1.1, cyc: 2.0, sl: 2.8};
  // Sigma
  seg(g, T(X0 + 0.15, 0), T(X1 - 0.15, 0), fg, 1.5);
  lab(g, T(X1 - 0.2, 0)[0] - 4, T(0, 0)[1] - 8, 'Σ', '', '', 17, fg, {upright: 1, align: 'right'});
  lab(g, T(X0 + 0.15, Y1)[0], T(0, Y1 - 0.35)[1], 'Σ', '', '+', 15, CV('--mut'), {upright: 1});
  lab(g, T(X0 + 0.15, Y0)[0], T(0, Y0 + 0.2)[1], 'Σ', '', '−', 15, CV('--mut'), {upright: 1});
  const ps = TH * al, z = zerosVVA(al, be), lo = Math.max(0, al), cur = onCurve(al, be);
  // segmento entre as dobras (Sigma^e em rosa, Sigma^s em ciano)
  const dcol = {o: fg, a: fg, p: fg};
  if (al > 0) { seg(g, P(0), P(ps), CV('--se'), lw.sl, [0.8]); seg(g, P(al), P(ps), CV('--se'), lw.sl, [0.8]); }
  if (al < 0) { seg(g, P(ps), P(0), CV('--ss'), lw.sl, [0.8]); seg(g, P(ps), P(al), CV('--ss'), lw.sl, [0.8]); }
  // órbitas pelas dobras (pretas) e pequenos trechos que chegam/saem das dobras
  path(g, up(0, PX_(0, be)), fg, lw.orb, [0.55]);
  path(g, dn(-be / 2, al), fg, lw.orb, [0.5]);
  path(g, [[T(XS(0) - 0.55, 0.6), T(XS(0) - 0.4, 0), T(XS(0) - 0.2, 0), P(0)]], fg, lw.orb, [0.5]);
  path(g, [[P(al), T(XS(al) - 0.2, 0), T(XS(al) - 0.6, 0), T(XS(al) - 0.75, -0.8)]], fg, lw.orb, [0.6]);
  // ciclos costurantes
  const cyc = (x, col, name) => {
    const u = up(x, PX_(x, be)), d = dn(PX_(x, be), x);
    path(g, u, col, lw.cyc, [0.45]); path(g, d, col, lw.cyc, [0.6]);
    queue[queue.length - 2].name = name;
  };
  if (al === 0 && be === 0) {
    path(g, up(0, 0), cs.crit, lw.cyc, [0.55]); path(g, dn(0, 0), cs.crit, lw.cyc, [0.55]);
    dcol.o = cs.crit;
  } else {
    if (cur === '1') { const xs = -K * al / LL; cyc(xs, cs.g3, '3'); }
    else if (z) {
      if (z.xp > lo + 1e-12) cyc(z.xp, cs.g1, '1');
      if (z.xm > lo + 1e-12) cyc(z.xm, cs.g2, '2');
    }
    if (cur === '2') { path(g, up(al, PX_(al, be)), cs.crit, lw.cyc, [0.45]); path(g, dn(-be / 2, al), cs.crit, lw.cyc, [0.55]); dcol.a = cs.crit; }
    if (cur === '3') { path(g, up(0, PX_(0, be)), cs.crit, lw.cyc, [0.55]); path(g, dn(be / 2, 0), cs.crit, lw.cyc, [0.55]); dcol.o = cs.crit; }
    // escape (alpha > 0, 0 < beta < beta2)
    if (al > 0 && be > 0 && be < C('2')(al)) {
      const x0 = Math.sqrt(be / -ELL);
      path(g, up(x0, -be / 2), cs.sl, lw.cyc, [0.55]);
      path(g, dn(-be / 2, al), cs.sl, lw.cyc, [0.5]);
      dcol.a = cs.sl;
      if (cur === '4') dcol.p = cs.sl;
      else if (be > C('4')(al)) seg(g, P(al), P(x0), cs.sl, lw.sl + 0.6, [0.7]);
      else { seg(g, P(0), P(x0), cs.sl, lw.sl + 0.6, [0.7]); dcol.o = cs.sl; }
    }
    // deslize (alpha < 0, beta3 < beta < 0)
    if (al < 0 && be < 0 && be > C('3')(al)) {
      const x1 = PYinv(be / 2, al, be);
      path(g, up(0, be / 2), cs.sl, lw.cyc, [0.55]);
      path(g, dn(be / 2, x1), cs.sl, lw.cyc, [0.55]);
      dcol.o = cs.sl;
      if (cur === '5') dcol.p = cs.sl;
      else if (be < C('5')(al)) seg(g, P(x1), P(0), cs.sl, lw.sl + 0.6, [0.7]);
      else { seg(g, P(x1), P(al), cs.sl, lw.sl + 0.6, [0.7]); dcol.a = cs.sl; }
    }
    // conexão regular (beta = 0)
    if (be === 0) { path(g, up(0, 0), cs.sl, lw.cyc, [0.55]); path(g, dn(0, al), cs.sl, lw.cyc, [0.5]); dcol.o = cs.sl; dcol.a = cs.sl; }
  }
  flush();
  // pontos
  if (al !== 0) {
    dot(g, P(ps), dcol.p);
    lab(g, P(ps)[0], P(ps)[1] + (al > 0 ? 20 : -9), GR.p, '', al > 0 ? 's' : 'u', 16, fg, {align: 'center'});
    dot(g, P(al), dcol.a);
    lab(g, P(al)[0], P(al)[1] + 21, GR.alpha, '', '', 16, fg, {align: 'center'});
  }
  dot(g, P(0), dcol.o);
  lab(g, P(0)[0], P(0)[1] - 9, '0', '', '', 16, fg, {upright: 1, align: 'center'});
  // q_X e q_Y
  const rq = [RS(be / 2), RS(-be / 2)];
  lab(g, T(rq[0], 0)[0] + 12, T(0, 0)[1] + (be >= 0 ? -6 : 18), '\u{1D45E}', 'X', '', 15, CV('--mut'), {align: 'center'});
  if (be !== 0) lab(g, T(rq[1], 0)[0] - 12, T(0, 0)[1] + (be >= 0 ? 18 : -6), '\u{1D45E}', 'Y', '', 15, CV('--mut'), {align: 'center'});
};
M.info = `
<p>Modelo geral do Capítulo 3: com <i>q<sub>X</sub></i> &minus; <i>q<sub>Y</sub></i> = &beta;,</p>
<p class="f">&Delta;(<i>x</i>) = &beta; + &ell;<i>x</i><sup>2</sup> &minus; <i>k</i>(<i>x</i> &minus; &alpha;)<sup>2</sup>, &nbsp; <i>p</i> = &theta;&alpha;,</p>
<p>com &ell; = &minus;1, <i>k</i> = &minus;2 (<i>L</i> = &ell; &minus; <i>k</i> = 1 &gt; 0) e &theta; = 0,45. As curvas são</p>
<p class="f">&beta;<sub>1</sub> = <span class="fr"><i>k</i>&ell;/<i>L</i></span> &alpha;<sup>2</sup>, &nbsp; &beta;<sub>2</sub> = &minus;&ell;&alpha;<sup>2</sup>, &nbsp; &beta;<sub>3</sub> = <i>k</i>&alpha;<sup>2</sup>,<br>&beta;<sub>4</sub> = &minus;&ell;&theta;<sup>2</sup>&alpha;<sup>2</sup>, &nbsp; &beta;<sub>5</sub> = <i>k</i>(1 &minus; &theta;)<sup>2</sup>&alpha;<sup>2</sup>.</p>
<p class="n">O retrato é esquemático: as posições sobre &Sigma; vêm dos mapas de retorno, comprimidas para caber na tela.</p>`;
