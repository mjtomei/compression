(function () {
  'use strict';
  var X = JSON.parse(document.getElementById('x-data').textContent);
  var DPS = X.dps, VS = X.voltages, NODES = X.nodes, ALIAS = X.alias || {};
  var state = { node: 'home', dp: X.default_dp, v: X.default_v, view: 'arch', ann: 'area' };
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var tip = $('#tip');

  /* ---------- hash <-> state. Grammar: [ncN-][vNNN-]node[-layout] ---------- */
  function parseHash(h) {
    var s = { node: 'home', dp: null, v: null, view: 'arch' };
    h = (h || '').replace(/^#/, '');
    if (!h) return s;
    var m = h.match(/^(nc[1-5])(?:-|$)/);
    if (m) { s.dp = m[1]; h = h.slice(m[0].length); }
    m = h.match(/^v(0\d\d)(?:-|$)/);
    if (m && VS.indexOf(m[1]) >= 0) { s.v = m[1]; h = h.slice(m[0].length); }
    if (/(^|-)layout$/.test(h)) { s.view = 'layout'; h = h.replace(/-?layout$/, ''); }
    if (/^layout-/.test(h)) { s.view = 'layout'; h = h.slice(7); }
    if (ALIAS[h]) h = ALIAS[h];
    if (!h) s.node = s.dp ? 'dp' : 'home';
    else if (NODES[h]) s.node = h;
    else s.node = 'home';
    return s;
  }
  function makeHash() {
    var parts = [];
    var n = NODES[state.node];
    if (state.node === 'home') return '';
    if (n.dp_dependent || state.node === 'dp') parts.push(state.dp);
    if (n.v_dependent && state.v !== X.default_v) parts.push('v' + state.v);
    if (state.node !== 'dp') parts.push(state.node);
    if (state.view === 'layout' && n.has_layout) parts.push('layout');
    return parts.join('-');
  }
  var settingHash = false;
  function pushHash() {
    var h = makeHash();
    if (location.hash.replace(/^#/, '') === h) return;
    settingHash = true;
    try { history.replaceState(null, '', h ? '#' + h : location.pathname + location.search); } catch (e) { location.hash = h; }
    setTimeout(function () { settingHash = false; }, 0);
  }

  /* ---------- rendering ---------- */
  function fmtAnn(a, kind) {
    if (!a) return '';
    if (kind === 'area') return a.area == null ? '' : a.area + '% area';
    if (kind === 'power') return a.power == null ? '' : a.power + '% power';
    if (kind === 'lat') return a.lat == null ? '' : a.lat;
    return '';
  }
  function annFor(nodeId, boxId) {
    var t = (X.ann[nodeId] || {})[state.dp];
    if (!t) return null;
    var byV = t[state.v] || t['*'];
    return byV ? byV[boxId] : null;
  }
  function render() {
    var n = NODES[state.node];
    if (!n) { state.node = 'home'; n = NODES.home; }
    if (state.view === 'layout' && !n.has_layout) state.view = 'arch';
    if (state.view === 'arch' && !n.has_arch && n.has_layout) state.view = 'layout';

    /* controls */
    $$('#ctl-dp button').forEach(function (b) { b.setAttribute('aria-pressed', String(b.dataset.dp === state.dp)); });
    $$('#ctl-v button').forEach(function (b) { b.setAttribute('aria-pressed', String(b.dataset.v === state.v)); });
    $$('#ctl-ann button').forEach(function (b) { b.setAttribute('aria-pressed', String(b.dataset.ann === state.ann)); });

    /* stage: one node section, one variant inside it */
    $$('.node').forEach(function (el) { el.hidden = el.dataset.node !== state.node; });
    var sec = $('.node[data-node="' + state.node + '"]');
    if (sec) {
      $$('.tabs button', sec).forEach(function (b) { b.setAttribute('aria-selected', String(b.dataset.view === state.view)); });
      $$('.view', sec).forEach(function (el) { el.hidden = el.dataset.view !== state.view; });
      $$('.variant', sec).forEach(function (el) {
        var dps = (el.dataset.dp || '*').split(' ');
        el.hidden = !(dps.indexOf('*') >= 0 || dps.indexOf(state.dp) >= 0);
      });
      /* links to blocks that the selected design point does not have */
      $$('.inside li[data-dps]', sec).forEach(function (li) { li.hidden = li.getAttribute('data-dps').split(' ').indexOf(state.dp) < 0; });
      /* annotations on the visible diagram */
      $$('.variant:not([hidden]) [data-ann]', sec).forEach(function (t) {
        var txt = state.ann === 'none' ? '' : fmtAnn(annFor(state.node, t.getAttribute('data-ann')), state.ann);
        var na = state.ann !== 'none' && !txt;
        t.textContent = na ? 'n/a' : txt;
        t.classList.toggle('na', na);
      });
      $$('[data-vshow]', sec).forEach(function (el) { el.hidden = el.dataset.vshow !== state.v; });
      $$('[data-fill]', sec).forEach(function (el) { fill(el); });
    }
    /* panel */
    $$('.pane').forEach(function (el) { el.hidden = el.dataset.node !== state.node; });
    var pane = $('.pane[data-node="' + state.node + '"]');
    if (pane) {
      $$('.variant', pane).forEach(function (el) {
        var dps = (el.dataset.dp || '*').split(' ');
        el.hidden = !(dps.indexOf('*') >= 0 || dps.indexOf(state.dp) >= 0);
      });
      $$('[data-vshow]', pane).forEach(function (el) { el.hidden = el.dataset.vshow !== state.v; });
      $$('[data-fill]', pane).forEach(function (el) { fill(el); });
    }
    $$('[data-dpname]').forEach(function (el) { el.textContent = DPS[state.dp].name; });
    $$('[data-vname]').forEach(function (el) { el.textContent = X.vnames[state.v]; });
    $$('.dp-table tbody tr[data-dp]').forEach(function (tr) { tr.classList.toggle('on', tr.dataset.dp === state.dp); });

    /* breadcrumb: walk parents */
    var chain = [], id = state.node, guard = 0;
    while (id && guard++ < 20) { chain.unshift(id); id = NODES[id].parent; }
    var bc = $('#crumbs');
    bc.textContent = '';
    var up = document.createElement('button');
    up.className = 'up'; up.type = 'button'; up.textContent = '↑ Out';
    up.disabled = chain.length < 2;
    up.setAttribute('aria-label', 'Go out one level');
    up.addEventListener('click', function () { go(chain[chain.length - 2]); });
    bc.appendChild(up);
    chain.forEach(function (cid, i) {
      if (i) { var s = document.createElement('span'); s.className = 'sep'; s.textContent = '›'; bc.appendChild(s); }
      var label = cid === 'dp' ? DPS[state.dp].name : NODES[cid].crumb;
      if (i === chain.length - 1) { var h = document.createElement('span'); h.className = 'here'; h.textContent = label; bc.appendChild(h); }
      else { var b = document.createElement('button'); b.type = 'button'; b.textContent = label; b.addEventListener('click', function () { go(cid); }); bc.appendChild(b); }
    });
    document.title = (state.node === 'home' ? '' : (state.node === 'dp' ? DPS[state.dp].name : NODES[state.node].crumb) + ' · ') + X.title;
    $$('[data-vrow]').forEach(function (tr) { tr.classList.toggle('on', tr.getAttribute('data-vrow') === state.v); });
    pushHash();
    try { document.dispatchEvent(new CustomEvent('xstate', { detail: { node: state.node, dp: state.dp, v: state.v } })); } catch (e) {}
  }
  /* cells that show a number for the current design point and voltage: data-fill="path.with.{dp}.{v}" */
  function fill(el) {
    var path = el.getAttribute('data-fill').replace('{dp}', state.dp).replace('{v}', state.v).split('.');
    var o = X.facts;
    for (var i = 0; i < path.length && o != null; i++) o = o[path[i]];
    el.textContent = o == null ? 'n/a' : o;
    el.classList.toggle('na', o == null);
  }
  function go(nodeId, opts) {
    opts = opts || {};
    if (ALIAS[nodeId]) nodeId = ALIAS[nodeId];
    if (!NODES[nodeId]) return;
    state.node = nodeId;
    if (opts.view) state.view = opts.view;
    if (opts.dp) state.dp = opts.dp;
    render();
    var st = $('.stage'); if (st) st.scrollTop = 0;
    var pn = $('.panel'); if (pn) pn.scrollTop = 0;
    if (!opts.keepFocus) { var h = $('.node:not([hidden]) h2'); if (h) { h.setAttribute('tabindex', '-1'); h.focus({ preventScroll: true }); } }
  }

  /* ---------- events ---------- */
  document.addEventListener('click', function (e) {
    var t = e.target.closest ? e.target.closest('[data-go], [data-dp-set], [data-mono]') : null;
    if (!t) return;
    if (t.hasAttribute('data-mono')) {
      if (window.parent !== window) { e.preventDefault(); window.parent.postMessage({ hbmGoto: t.getAttribute('data-mono') }, '*'); }
      return;
    }
    e.preventDefault();
    if (t.hasAttribute('data-dp-set')) { state.dp = t.getAttribute('data-dp-set'); }
    var target = t.getAttribute('data-go');
    if (!target) { render(); return; }
    var p = parseHash(target);
    go(p.node, { dp: p.dp, view: t.getAttribute('data-view') || (p.view === 'layout' ? 'layout' : state.view) });
  });
  document.addEventListener('keydown', function (e) {
    var t = e.target;
    if ((e.key === 'Enter' || e.key === ' ') && t.matches && t.matches('[data-go]:not(button):not(a), tr[data-dp-set]')) { e.preventDefault(); t.click(); }
    if (e.key === 'Escape') { var p = NODES[state.node].parent; if (p) go(p); }
  });
  $$('#ctl-dp button').forEach(function (b) { b.addEventListener('click', function () { state.dp = b.dataset.dp; render(); }); });
  $$('#ctl-v button').forEach(function (b) { b.addEventListener('click', function () { state.v = b.dataset.v; render(); }); });
  $$('#ctl-ann button').forEach(function (b) { b.addEventListener('click', function () { state.ann = b.dataset.ann; render(); }); });
  $$('.tabs button').forEach(function (b) { b.addEventListener('click', function () { state.view = b.dataset.view; render(); }); });
  window.addEventListener('hashchange', function () {
    if (settingHash) return;
    var p = parseHash(location.hash);
    state.node = p.node; if (p.dp) state.dp = p.dp; if (p.v) state.v = p.v; state.view = p.view;
    render();
  });

  /* the monograph embeds this page in an overlay and steers it with messages */
  window.addEventListener('message', function (e) {
    var d = e.data || {};
    if (typeof d.hbmTheme === 'string') {
      if (d.hbmTheme) document.documentElement.setAttribute('data-theme', d.hbmTheme); else document.documentElement.removeAttribute('data-theme');
    }
    if (typeof d.hbmOpen === 'string' && /^[A-Za-z0-9-]*$/.test(d.hbmOpen)) {
      var p = parseHash(d.hbmOpen);
      if (p.v) state.v = p.v;
      go(p.node, { dp: p.dp, view: p.view, keepFocus: true });
    }
  });

  /* read-outs */
  function showTip(text, x, y) {
    tip.textContent = text; tip.classList.add('on');
    var r = tip.getBoundingClientRect();
    tip.style.left = Math.min(Math.max(8, x + 14), window.innerWidth - r.width - 8) + 'px';
    tip.style.top = Math.max(8, (y + 18 + r.height > window.innerHeight ? y - r.height - 12 : y + 18)) + 'px';
  }
  function hideTip() { tip.classList.remove('on'); }
  document.addEventListener('pointermove', function (e) {
    var t = e.target.closest ? e.target.closest('[data-tip]') : null;
    if (t) showTip(t.getAttribute('data-tip'), e.clientX, e.clientY); else hideTip();
  });
  document.addEventListener('focusin', function (e) {
    var t = e.target.closest ? e.target.closest('[data-tip]') : null;
    if (!t) return;
    var r = t.getBoundingClientRect(); showTip(t.getAttribute('data-tip'), r.left + r.width / 2, r.top + r.height / 2);
  });
  document.addEventListener('focusout', hideTip);

  /* start */
  var p0 = parseHash(location.hash);
  state.node = p0.node; if (p0.dp) state.dp = p0.dp; if (p0.v) state.v = p0.v; state.view = p0.view;
  if (window.parent === window) $$('[data-mono]').forEach(function (a) { a.setAttribute('href', 'index.html#' + a.getAttribute('data-mono')); });
  render();
})();
