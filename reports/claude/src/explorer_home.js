/* Frontier chart on the explorer's home node: drawn in the page so that corpus, protocol, block size,
   cost axis and supply voltage can be switched. Data: X.facts.frontier (compression from src/facts/frontier.json; cost from the fixed-clock roll-up in xlib.py). */
(function () {
  'use strict';
  var host = document.getElementById('home-chart');
  if (!host) return;
  var X = JSON.parse(document.getElementById('x-data').textContent);
  var F = X.facts.frontier, ORDER = F.order;
  var st = { corpus: 'cpu', proto: 'seen', blk: '4k', cost: 'area', v: X.default_v, dp: X.default_dp };
  var NS = 'http://www.w3.org/2000/svg';
  /* NC-1 on held-out workloads under the five-fold protocol that NC-4 and NC-5 use (bits per byte); its frontier value is leave-one-workload-out */
  var FIVEFOLD_NC1 = { cpu: { '4k': 4.3132, '512': 4.4767 }, gpu: { '4k': 6.3335, '512': 6.3795 } };
  var HASV = function () { return F.volts.indexOf(st.v) >= 0; };
  var NOV = '0.45 V was not evaluated under the fixed clock';
  var COST = {
    area: { label: 'Codec area for 1 TB/s, mm² at 7 nm (modelled roll-up; no chip is built with these lane counts)', unit: ' mm²', get: function (p) { return p.area[st.v]; }, fmt: function (v) { return v >= 100 ? Math.round(v).toLocaleString('en-US') : v.toFixed(1); } },
    energy: { label: 'Codec energy at 1 TB/s, all lanes active, GPU data, pJ per logical bit at 7 nm (modelled roll-up)', unit: ' pJ/bit', get: function (p) { return p.energy[st.v]; }, fmt: function (v) { return v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2); } },
    params: { label: 'Ternary parameters', unit: '', get: function (p) { return p.params; }, fmt: function (v) { return v >= 1e6 ? (v / 1e6).toFixed(2) + ' M' : (v / 1e3).toFixed(1) + ' K'; } }
  };
  function cellOf(obj, f) { var v = obj ? obj[st.v] : null; return v == null ? 'n/a' : f(v); }
  function el(tag, attrs, text) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    return e;
  }
  function ratioOf(b) { return b.ratio != null ? b.ratio : 8 / b.bpb; }
  function niceLog(lo, hi) {
    var t = [], d = Math.floor(Math.log10(lo));
    for (; Math.pow(10, d) <= hi * 1.001; d++) [1, 2, 5].forEach(function (m) { var v = m * Math.pow(10, d); if (v >= lo * 0.999 && v <= hi * 1.001) t.push(v); });
    return t;
  }
  function floorNice(v) { var d = Math.pow(10, Math.floor(Math.log10(v))); var m = v / d; return (m >= 5 ? 5 : m >= 2 ? 2 : 1) * d; }
  function ceilNice(v) { var d = Math.pow(10, Math.floor(Math.log10(v))); var m = v / d; return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * d; }
  function tickLabel(v) { return v >= 1e6 ? (v / 1e6) + ' M' : v >= 1e3 ? (v / 1e3) + ' K' : String(v); }

  function draw() {
    var cost = (st.cost !== 'params' && !HASV()) ? 'params' : st.cost;   /* no roll-up at this voltage: fall back to parameters */
    var C = COST[cost];
    var pts = ORDER.map(function (id) {
      var p = F.points[id];
      return { id: id, name: X.dps[id].name, x: C.get(p), bpb: p.bpb[st.corpus][st.proto][st.blk], r: 8 / p.bpb[st.corpus][st.proto][st.blk], p: p };
    });
    var bases = (F.baselines[st.corpus][st.blk] || []).map(function (b) { return { name: b.name, r: ratioOf(b), kind: b.kind }; });
    var W = 880, H = 430, ml = 58, mr = 196, mt = 18, mb = 50, pw = W - ml - mr, ph = H - mt - mb;
    var xs = pts.map(function (d) { return d.x; });
    var lo = Math.min.apply(null, xs), hi = Math.max.apply(null, xs);
    if (cost === 'area') lo = Math.min(lo, F.budget.phy_mm2);
    if (cost === 'energy') lo = Math.min(lo, 1);
    lo = floorNice(lo * 0.8); hi = ceilNice(hi * 1.15);
    var ymax = Math.max.apply(null, pts.map(function (d) { return d.r; }).concat(bases.map(function (b) { return b.r; })));
    ymax = Math.ceil(ymax * 2 + 0.3) / 2;
    var sx = function (v) { return ml + pw * (Math.log(v) - Math.log(lo)) / (Math.log(hi) - Math.log(lo)); };
    var sy = function (v) { return mt + ph * (1 - (v - 1) / (ymax - 1)); };
    var svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, width: W, height: H, role: 'img', 'class': 'dg',
      'aria-label': 'Compression ratio of the five design points against ' + C.label + ', with baseline compressors as horizontal lines' });
    var y, g, i;
    for (y = 1; y <= ymax + 1e-9; y += 0.5) {
      svg.appendChild(el('path', { d: 'M' + ml + ',' + sy(y) + 'H' + (ml + pw), 'class': y === 1 ? 'axis' : 'grid' }));
      svg.appendChild(el('text', { x: ml - 8, y: sy(y) + 4, 'text-anchor': 'end', 'font-size': 11.5, 'class': 't-2' }, y.toFixed(1) + '×'));
    }
    niceLog(lo, hi).forEach(function (t) {
      svg.appendChild(el('path', { d: 'M' + sx(t) + ',' + (mt + ph) + 'v5', 'class': 'axis' }));
      svg.appendChild(el('text', { x: sx(t), y: mt + ph + 18, 'text-anchor': 'middle', 'font-size': 11.5, 'class': 't-2' }, tickLabel(t)));
    });
    svg.appendChild(el('text', { x: ml + pw / 2, y: H - 8, 'text-anchor': 'middle', 'font-size': 12.5 }, C.label + (cost === 'params' ? '' : ', at ' + X.vnames[st.v])));
    svg.appendChild(el('text', { transform: 'translate(15,' + (mt + ph / 2) + ') rotate(-90)', 'text-anchor': 'middle', 'font-size': 12.5 }, 'Compression ratio'));

    /* reference markers: three reference areas, and the energy break-even curve */
    if (cost === 'area') {
      [[F.budget.phy_mm2, 'HBM3E PHY: 16 mm² (assumed)'], [60, 'base-die logic: 50–70 mm²'], [100, 'I/O chiplet: about 100 mm² a stack']].forEach(function (b, k) {
        if (b[0] < lo || b[0] > hi) return;
        svg.appendChild(el('path', { d: 'M' + sx(b[0]) + ',' + mt + 'V' + (mt + ph), 'class': 'wire2', 'stroke-dasharray': '5 4' }));
        svg.appendChild(el('text', { transform: 'translate(' + (sx(b[0]) + (k ? 13 : -5)) + ',' + (mt + 6) + ') rotate(-90)', 'text-anchor': 'end', 'font-size': 11, 'class': 't-2 halo' }, b[1]));
      });
    }
    if (cost === 'energy') {
      var d = '', r, e, first = true;
      for (r = 1.02; r <= ymax + 1e-9; r += 0.02) {
        e = F.budget.hbm_pj_per_bit * (1 - 1 / r);
        if (e < lo || e > hi) continue;
        d += (first ? 'M' : 'L') + sx(e).toFixed(1) + ',' + sy(r).toFixed(1); first = false;
      }
      if (d) {
        svg.appendChild(el('path', { d: d, 'class': 'wire2', 'stroke-dasharray': '5 4', fill: 'none' }));
        var ee = F.budget.hbm_pj_per_bit * (1 - 1 / ymax);
        svg.appendChild(el('text', { x: sx(Math.min(Math.max(ee, lo), hi)) + 8, y: mt + 12, 'font-size': 11, 'class': 't-2 halo' }, 'break-even: codec energy = HBM energy saved'));
        svg.appendChild(el('text', { x: sx(Math.min(Math.max(ee, lo), hi)) + 8, y: mt + 25, 'font-size': 11, 'class': 't-2 halo' }, '(left of the curve saves energy; assumes 4.0 pJ/bit)'));
      }
    }
    /* baselines: horizontal reference lines, labelled in the right margin */
    var labs = bases.map(function (b) { return { b: b, y: sy(b.r) }; }).sort(function (a, b) { return a.y - b.y; });
    for (i = 1; i < labs.length; i++) if (labs[i].y - labs[i - 1].y < 14) labs[i].y = labs[i - 1].y + 14;
    for (i = labs.length - 2; i >= 0; i--) if (labs[i + 1].y > mt + ph + 4 && labs[i + 1].y - labs[i].y < 14) labs[i].y = labs[i + 1].y - 14;
    labs.forEach(function (L) {
      var yy = sy(L.b.r);
      g = el('g', { 'class': 'm', tabindex: 0, 'data-tip': L.b.name + '\n' + L.b.r.toFixed(3) + '× (' + (8 / L.b.r).toFixed(3) + ' bits per byte)\n' + (L.b.kind === 'hardware' ? 'hardware memory compressor' : 'software compressor') + ', no cost on this axis' });
      g.appendChild(el('path', { d: 'M' + ml + ',' + yy + 'H' + (ml + pw), 'class': 'k-mute refln', fill: 'none' }));
      g.appendChild(el('path', { d: 'M' + ml + ',' + (yy - 5) + 'h' + pw + 'v10h' + (-pw) + 'Z', 'class': 'hit' }));
      g.appendChild(el('path', { d: 'M' + (ml + pw) + ',' + yy + 'L' + (ml + pw + 8) + ',' + L.y, 'class': 'k-mute refln', fill: 'none' }));
      g.appendChild(el('text', { x: ml + pw + 11, y: L.y + 4, 'font-size': 11.5, 'class': 't-2' }, L.b.name + '  ' + L.b.r.toFixed(2) + '×'));
      svg.appendChild(g);
    });
    /* our frontier */
    svg.appendChild(el('path', { d: pts.map(function (p, k) { return (k ? 'L' : 'M') + sx(p.x).toFixed(1) + ',' + sy(p.r).toFixed(1); }).join(''), 'class': 'ln k-ink-2', style: 'stroke:var(--ink-2)' }));
    pts.forEach(function (p, k) {
      var cx = sx(p.x), cy = sy(p.r), sel = p.id === st.dp;
      g = el('g', { 'class': 'm', tabindex: 0, role: 'link', 'data-go': p.id, 'aria-label': p.name + ', open',
        'data-tip': p.name + ' · ' + p.p.params.toLocaleString('en-US') + ' ternary parameters\n' + p.r.toFixed(3) + '× (' + p.bpb.toFixed(4) + ' bits per byte)\n' +
          (cost === 'params' ? '' : C.fmt(p.x) + C.unit + ' at ' + X.vnames[st.v] + '\n') + 'Click to open the design point' });
      g.appendChild(el('circle', { cx: cx, cy: cy, r: 16, 'class': 'hit' }));
      if (sel) g.appendChild(el('circle', { cx: cx, cy: cy, r: 11, fill: 'none', style: 'stroke:var(--ink);stroke-width:1.5' }));
      g.appendChild(el('circle', { cx: cx, cy: cy, r: 7, 'class': 'mk ring f-' + p.id }));
      var above = k % 2 === 0 || k === pts.length - 1;
      g.appendChild(el('text', { x: cx, y: cy + (above ? -15 : 24), 'text-anchor': 'middle', 'font-size': 12.5, 'class': 't-b halo' }, p.name));
      svg.appendChild(g);
    });
    host.textContent = '';
    host.appendChild(svg);

    /* the table twin */
    var tb = document.getElementById('home-rows');
    if (tb) {
      var best = bases.reduce(function (a, b) { return !a || b.r > a.r ? b : a; }, null);
      var rows = pts.map(function (p) {
        var cmp = best ? (p.r / best.r - 1) * 100 : null;
        return '<tr data-dp="' + p.id + '" data-dp-set="' + p.id + '" data-go="dp" tabindex="0" role="link"' + (p.id === st.dp ? ' class="on"' : '') + '>' +
          '<th><i class="sw b-' + p.id + '"></i>' + p.name + '</th><td class="n">' + p.p.params.toLocaleString('en-US') + '</td><td class="n">' + p.bpb.toFixed(3) + '</td><td class="n">' + p.r.toFixed(2) + '×</td>' +
          '<td class="n">' + (cmp == null ? '–' : (cmp >= 0 ? '+' : '−') + Math.abs(cmp).toFixed(1) + '%') + '</td>' +
          '<td class="n">' + cellOf(p.p.lanes, String) + '</td><td class="n">' + cellOf(p.p.area, COST.area.fmt) + '</td><td class="n">' + cellOf(p.p.area3, COST.area.fmt) + '</td>' +
          '<td class="n">' + cellOf(p.p.watts, function (v) { return v >= 100 ? Math.round(v).toLocaleString('en-US') : v.toFixed(1); }) + '</td><td class="n">' + cellOf(p.p.energy, COST.energy.fmt) + '</td></tr>';
      }).join('');
      rows += bases.map(function (b) {
        return '<tr class="base"><th>' + b.name + '</th><td class="n">–</td><td class="n">' + (8 / b.r).toFixed(3) + '</td><td class="n">' + b.r.toFixed(2) + '×</td><td class="n">' + (b === best ? 'best baseline' : '') + '</td><td class="n">–</td><td class="n">–</td><td class="n">–</td><td class="n">–</td><td class="n">–</td></tr>';
      }).join('');
      tb.innerHTML = rows;
    }
    var cap = document.getElementById('home-cap');
    if (cap) cap.textContent = (st.corpus === 'cpu' ? 'CPU memory corpus, 20 non-adversarial workloads' : 'GPU memory corpus, 18 non-adversarial workloads') + ' · ' +
      (st.blk === '4k' ? '4 KB blocks' : '512 B blocks') + ' · ' + (st.proto === 'seen' ? 'workloads seen in training' : 'workloads held out of training') + ' · ' + X.vnames[st.v] +
      (HASV() ? '' : ' \u00b7 ' + NOV + (st.cost === 'params' ? '' : '; the chart shows parameters instead'));
    var pn = document.getElementById('home-proto');
    if (pn) {
      pn.hidden = st.proto === 'seen';
      pn.innerHTML = st.proto === 'seen' ? '' : '<b>Held out</b> joins two protocols. NC-1 to NC-3: each workload held out in turn. NC-4 and NC-5: five folds, ' +
        'a fifth of the workloads held out at a time. For NC-1 the five-fold protocol gives ' + FIVEFOLD_NC1[st.corpus][st.blk].toFixed(2) +
        ' bits per byte against ' + F.points.nc1.bpb[st.corpus].unseen[st.blk].toFixed(2) +
        ', a larger difference than the smallest one among NC-3, NC-4 and NC-5 here.';
    }
    Array.prototype.forEach.call(document.querySelectorAll('[data-home]'), function (b) {
      var kv = b.getAttribute('data-home').split(':');
      b.setAttribute('aria-pressed', String(st[kv[0]] === kv[1]));
    });
  }
  document.addEventListener('click', function (e) {
    var b = e.target.closest ? e.target.closest('[data-home]') : null;
    if (!b) return;
    var kv = b.getAttribute('data-home').split(':');
    st[kv[0]] = kv[1];
    draw();
  });
  document.addEventListener('xstate', function (e) { st.v = e.detail.v; st.dp = e.detail.dp; if (e.detail.node === 'home') draw(); });
  draw();
})();
