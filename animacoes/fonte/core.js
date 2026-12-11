// ---------------------------------------------------------------------------
// Núcleo comum das animações (plano de parâmetros, controles, tema, desenho).
// O modelo específico (VV-A ou VI) define o objeto global M antes deste script.
// ---------------------------------------------------------------------------
const $ = id => document.getElementById(id);
const CV = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const FMATH = "'LMMath','LM12','Latin Modern Math',serif";
const FTEXT = "'LM12','LMMath','Latin Modern Roman',serif";
const GR = {alpha:'\u{1D6FC}', beta:'\u{1D6FD}', gamma:'\u{1D6FE}', p:'\u{1D45D}', R:'\u{1D445}', x:'\u{1D465}', v:'\u{1D463}'};

let a = M.start[0], b = M.start[1];
let play = false, th = 0, last = 0, spd = 0.35, hold = 0, reg0 = null;

// ---------- rótulos matemáticos (base, índice, expoente) ----------
function lab(g, x, y, base, sub, sup, size, col, opt) {
  opt = opt || {};
  g.save();
  g.fillStyle = col;
  g.textBaseline = 'alphabetic';
  const fb = (opt.upright ? FTEXT : FMATH);
  g.font = size + 'px ' + fb;
  const sm = size * 0.7;
  let w = g.measureText(base).width;
  g.font = sm + 'px ' + FTEXT;
  const ws = sub ? g.measureText(sub).width : 0;
  g.font = sm + 'px ' + (opt.supMath ? FMATH : FTEXT);
  const wp = sup ? g.measureText(sup).width : 0;
  let total = w + Math.max(ws, wp);
  let x0 = x;
  if (opt.align === 'center') x0 = x - total / 2;
  else if (opt.align === 'right') x0 = x - total;
  g.font = size + 'px ' + fb;
  g.fillText(base, x0, y);
  if (sub) { g.font = sm + 'px ' + FTEXT; g.fillText(sub, x0 + w + 0.5, y + size * 0.28); }
  if (sup) { g.font = sm + 'px ' + (opt.supMath ? FMATH : FTEXT); g.fillText(sup, x0 + w + 0.5, y - size * 0.42); }
  g.restore();
}

// ---------- Bézier com setas (estilo TikZ: marca=p) ----------
function bz(t, p0, p1, p2, p3) {
  const s = 1 - t;
  return [s*s*s*p0[0] + 3*s*s*t*p1[0] + 3*s*t*t*p2[0] + t*t*t*p3[0],
          s*s*s*p0[1] + 3*s*s*t*p1[1] + 3*s*t*t*p2[1] + t*t*t*p3[1]];
}
function bzd(t, p0, p1, p2, p3) {
  const s = 1 - t;
  return [3*s*s*(p1[0]-p0[0]) + 6*s*t*(p2[0]-p1[0]) + 3*t*t*(p3[0]-p2[0]),
          3*s*s*(p1[1]-p0[1]) + 6*s*t*(p2[1]-p1[1]) + 3*t*t*(p3[1]-p2[1])];
}
function arrowHead(g, x, y, dx, dy, col, sz) {
  const n = Math.hypot(dx, dy) || 1, ux = dx / n, uy = dy / n, s = sz || 6;
  g.save(); g.fillStyle = col; g.beginPath();
  g.moveTo(x + ux * s, y + uy * s);
  g.lineTo(x - ux * s * 0.9 - uy * s * 0.62, y - uy * s * 0.9 + ux * s * 0.62);
  g.lineTo(x - ux * s * 0.45, y - uy * s * 0.45);
  g.lineTo(x - ux * s * 0.9 + uy * s * 0.62, y - uy * s * 0.9 - ux * s * 0.62);
  g.closePath(); g.fill(); g.restore();
}
// desenha uma lista de segmentos cúbicos (em coordenadas de tela) com marcas em frações do comprimento
function path(g, segs, col, lw, marks, asz) {
  if (!segs.length) return;
  g.save(); g.strokeStyle = col; g.lineWidth = lw; g.lineCap = 'round'; g.lineJoin = 'round';
  g.beginPath(); g.moveTo(...segs[0][0]);
  for (const s of segs) g.bezierCurveTo(...s[1], ...s[2], ...s[3]);
  g.stroke(); g.restore();
  if (!marks || !marks.length) return;
  // comprimento por amostragem
  const pts = [];
  for (let k = 0; k < segs.length; k++) for (let i = 0; i <= 24; i++) {
    const t = i / 24; pts.push({k, t, p: bz(t, ...segs[k])});
  }
  const L = [0];
  for (let i = 1; i < pts.length; i++) L.push(L[i-1] + Math.hypot(pts[i].p[0]-pts[i-1].p[0], pts[i].p[1]-pts[i-1].p[1]));
  const tot = L[L.length-1];
  if (tot < 6) return;
  for (const m of marks) {
    const target = m * tot; let i = 1;
    while (i < L.length - 1 && L[i] < target) i++;
    const q = pts[i], d = bzd(q.t, ...segs[q.k]);
    arrowHead(g, q.p[0], q.p[1], d[0], d[1], col, asz || 4 + lw * 1.6);
  }
}
function seg(g, A, B, col, lw, marks) {   // segmento reto com marcas
  path(g, [[A, [A[0]+(B[0]-A[0])/3, A[1]+(B[1]-A[1])/3], [A[0]+2*(B[0]-A[0])/3, A[1]+2*(B[1]-A[1])/3], B]], col, lw, marks);
}
function dot(g, P, fill, r) {
  g.save(); g.beginPath(); g.arc(P[0], P[1], r || 4.2, 0, 7);
  g.fillStyle = fill; g.fill(); g.lineWidth = 1.2; g.strokeStyle = CV('--canvas'); g.stroke(); g.restore();
}

// ---------- telas ----------
const cvs = {P: $('cp'), F: $('cf')}, ratio = {P: 0.78, F: M.portraitRatio || 0.62}, ctx = {}, dim = {};
function fit() {
  for (const n in cvs) {
    const c = cvs[n], d = devicePixelRatio || 1, w = c.clientWidth, h = w * ratio[n];
    c.width = w * d; c.height = h * d; c.style.height = h + 'px';
    const g = c.getContext('2d'); g.setTransform(d, 0, 0, d, 0, 0); ctx[n] = g; dim[n] = [w, h];
  }
  draw();
}

// ---------- plano de parâmetros ----------
const PM = {l: 30, r: 30, t: 22, b: 22};
const PX = al => PM.l + (al + M.A) / (2 * M.A) * (dim.P[0] - PM.l - PM.r);
const PY = be => PM.t + (M.B - be) / (2 * M.B) * (dim.P[1] - PM.t - PM.b);
const IPX = x => ((x - PM.l) / (dim.P[0] - PM.l - PM.r)) * 2 * M.A - M.A;
const IPY = y => M.B - ((y - PM.t) / (dim.P[1] - PM.t - PM.b)) * 2 * M.B;

function onCurve(al, be) {     // devolve o id da curva sobre a qual (al, be) está, ou null
  for (const c of M.curves) if (c.side * al > 0 && Math.abs(be - c.f(al)) < 1e-9 * M.B) return c.id;
  return null;
}
function drawPlane() {
  const g = ctx.P, [W, H] = dim.P, fg = CV('--fg'), mut = CV('--mut'), acc = CV('--acc');
  g.clearRect(0, 0, W, H);
  g.save(); g.lineCap = 'round';
  // eixos com setas
  g.strokeStyle = fg; g.lineWidth = 1.3;
  g.beginPath(); g.moveTo(PX(-M.A) - 8, PY(0)); g.lineTo(PX(M.A) + 12, PY(0)); g.moveTo(PX(0), PY(-M.B) + 8); g.lineTo(PX(0), PY(M.B) - 12); g.stroke();
  arrowHead(g, PX(M.A) + 14, PY(0), 1, 0, fg, 7); arrowHead(g, PX(0), PY(M.B) - 14, 0, -1, fg, 7);
  lab(g, PX(M.A) + 4, PY(0) + 18, GR.alpha, '', '', 16, fg);
  lab(g, PX(0) + 8, PY(M.B) - 4, GR.beta, '', '', 16, fg);
  // curvas
  const cur = onCurve(a, b);
  for (const c of M.curves) {
    const hi = (cur === c.id);
    g.strokeStyle = hi ? acc : fg; g.lineWidth = hi ? 3.2 : 2.2; g.beginPath();
    let first = true, le = null;
    for (let i = 0; i <= 120; i++) {
      const al = c.side * M.A * i / 120, be = c.f(al);
      if (Math.abs(be) > M.B) { first = true; continue; }
      if (first) { g.moveTo(PX(al), PY(be)); first = false; } else g.lineTo(PX(al), PY(be));
      le = [al, be];
    }
    g.stroke();
    if (le) lab(g, PX(le[0]) + (c.side > 0 ? 5 : -5), PY(le[1]) + (le[1] > 0 ? -4 : 14), GR.beta, c.id, '', 15, hi ? acc : fg, {align: c.side > 0 ? 'left' : 'right'});
  }
  // rótulos das regiões
  for (const r of M.regionLabels) lab(g, PX(r.at[0] * M.A), PY(r.at[1](r.at[0] * M.A)), GR.R, r.n, '', 15, mut, {align: 'center'});
  // origem e ponto atual
  dot(g, [PX(0), PY(0)], fg, 3.2);
  g.beginPath(); g.arc(PX(a), PY(b), 6.5, 0, 7); g.fillStyle = acc; g.fill();
  g.lineWidth = 2; g.strokeStyle = CV('--canvas'); g.stroke();
  if (hold > performance.now()) { g.beginPath(); g.arc(PX(a), PY(b), 12 + 3 * Math.sin(performance.now() / 110), 0, 7); g.strokeStyle = acc; g.lineWidth = 1.6; g.stroke(); }
  g.restore();
}

// ---------- região atual (para a pausa nas bifurcações) ----------
function regionKey(al, be) {
  const c = onCurve(al, be); if (c) return 'c' + c;
  if (al === 0 && be === 0) return 'O';
  if (al === 0) return be > 0 ? 'a0p' : 'a0n';
  if (be === 0) return al > 0 ? 'b0p' : 'b0n';
  return M.region(al, be);
}

// ---------- painel de estado ----------
function drawStatus() {
  const S = M.classify(a, b);
  $('va').textContent = a.toFixed(3); $('vb').textContent = b.toFixed(3);
  $('sa').value = a; $('sb').value = b;
  $('reg').innerHTML = S.where;
  $('st').innerHTML = S.items.map(([c, t]) => '<li style="--c:var(' + c + ')">' + t + '</li>').join('');
}
function draw() {
  if (!ctx.P) return;
  drawPlane();
  const g = ctx.F, [W, H] = dim.F;
  g.clearRect(0, 0, W, H);
  M.portrait(g, W, H, a, b);
  drawStatus();
}

// ---------- interação ----------
function snap() {
  // encosta no eixo ou na curva mais próxima quando o ponto está a poucos pixels dela
  if (Math.abs(PX(a) - PX(0)) < 4) a = 0;
  let best = null, bd = 4;
  const cand = [0];
  for (const c of M.curves) if (c.side * a > 0) cand.push(c.f(a));
  for (const v of cand) { const d = Math.abs(PY(b) - PY(v)); if (d < bd) { bd = d; best = v; } }
  if (best !== null) b = best;
}
let drag = false;
function pick(e) {
  const r = cvs.P.getBoundingClientRect();
  a = Math.max(-M.A, Math.min(M.A, IPX(e.clientX - r.left)));
  b = Math.max(-M.B, Math.min(M.B, IPY(e.clientY - r.top)));
  snap(); draw();
}
cvs.P.onpointerdown = e => { drag = true; stop(); cvs.P.setPointerCapture(e.pointerId); pick(e); };
cvs.P.onpointermove = e => { if (drag) pick(e); };
cvs.P.onpointerup = () => drag = false;
$('sa').min = -M.A; $('sa').max = M.A; $('sa').step = M.A / 500;
$('sb').min = -M.B; $('sb').max = M.B; $('sb').step = M.B / 500;
$('sa').oninput = e => { stop(); a = +e.target.value; snap(); draw(); };
$('sb').oninput = e => { stop(); b = +e.target.value; snap(); draw(); };
$('sv').oninput = e => { spd = +e.target.value; $('vv').textContent = spd.toFixed(2) + '×'; };
const stop = () => { play = false; $('play').textContent = '▶ Animar'; };
$('play').onclick = () => {
  play = !play; $('play').textContent = play ? '⏸ Pausar' : '▶ Animar';
  if (play) { th = Math.atan2(b / (M.ell[1] * M.B), a / (M.ell[0] * M.A)); last = 0; reg0 = regionKey(a, b); requestAnimationFrame(loop); }
};
$('orig').onclick = () => { stop(); a = 0; b = 0; draw(); };
// botões "ir para"
const goto = $('goto');
for (const c of M.curves) {
  const bt = document.createElement('button'); bt.innerHTML = 'β<sub>' + c.id + '</sub>';
  bt.onclick = () => { stop(); if (c.side * a <= 0.15 * M.A) a = c.side * 0.6 * M.A; b = c.f(a); draw(); };
  goto.appendChild(bt);
}
for (const r of M.regionLabels) {
  const bt = document.createElement('button'); bt.innerHTML = 'R<sub>' + r.n + '</sub>';
  bt.onclick = () => { stop(); a = r.at[0] * M.A; b = r.at[1](a); draw(); };
  goto.appendChild(bt);
}

function loop(t) {
  if (!play) return;
  if (t < hold) { last = t; draw(); requestAnimationFrame(loop); return; }
  const dt = last ? Math.min(0.05, (t - last) / 1000) : 0; last = t; th += dt * spd;
  const na = M.ell[0] * M.A * Math.cos(th), nb = M.ell[1] * M.B * Math.sin(th);
  const k1 = regionKey(na, nb);
  if ($('pz').checked && k1 !== reg0) {
    // localiza a fronteira atravessada entre (a,b) e (na,nb) e para sobre ela
    let lo = 0, hi = 1;
    for (let i = 0; i < 50; i++) { const m = (lo + hi) / 2; if (regionKey(a + (na - a) * m, b + (nb - b) * m) === reg0) lo = m; else hi = m; }
    const m = hi; let ca = a + (na - a) * m, cb = b + (nb - b) * m;
    // encaixa exatamente na curva ou no eixo mais próximo
    let best = null, bd = 1e9;
    for (const c of M.curves) if (c.side * ca > 0) { const d = Math.abs(cb - c.f(ca)); if (d < bd) { bd = d; best = () => { cb = c.f(ca); }; } }
    if (Math.abs(cb) < bd) { bd = Math.abs(cb); best = () => { cb = 0; }; }
    if (Math.abs(ca) / M.A * M.B < bd) { best = () => { ca = 0; }; }
    if (best) best();
    a = ca; b = cb; reg0 = regionKey(na, nb); hold = t + 1400; draw(); requestAnimationFrame(loop); return;
  }
  reg0 = k1; a = na; b = nb; draw(); requestAnimationFrame(loop);
}

// ---------- tema ----------
const TKEY = 'autoconexoes-tema';
function theme(t) { document.documentElement.setAttribute('data-theme', t); $('thm').textContent = t === 'dark' ? 'Tema claro' : 'Tema escuro'; try { localStorage.setItem(TKEY, t); } catch (e) {} draw(); }
$('thm').onclick = () => theme(document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');

addEventListener('resize', fit);
new ResizeObserver(fit).observe(document.querySelector('.grid'));
fit();
try { if (localStorage.getItem(TKEY) === 'dark') theme('dark'); } catch (e) {}
if (document.fonts) document.fonts.ready.then(draw);
