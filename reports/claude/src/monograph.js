(function () {
  'use strict';
  var tip = document.getElementById('tip');
  var xo = document.getElementById('xo');
  var frame = document.getElementById('xo-frame');
  var where = document.getElementById('xo-where');
  var lastFocus = null;

  /* Read-outs: the same text on hover and on keyboard focus */
  function showTip(text, x, y) {
    tip.textContent = text;
    tip.classList.add('on');
    var r = tip.getBoundingClientRect();
    var left = Math.min(Math.max(8, x + 14), window.innerWidth - r.width - 8);
    var top = y + 18 + r.height > window.innerHeight ? y - r.height - 12 : y + 18;
    tip.style.left = left + 'px';
    tip.style.top = Math.max(8, top) + 'px';
  }
  function hideTip() { tip.classList.remove('on'); }
  document.addEventListener('pointermove', function (e) {
    var t = e.target.closest ? e.target.closest('[data-tip]') : null;
    if (t) showTip(t.getAttribute('data-tip'), e.clientX, e.clientY); else hideTip();
  });
  document.addEventListener('pointerleave', hideTip);
  document.addEventListener('focusin', function (e) {
    var t = e.target.closest ? e.target.closest('[data-tip]') : null;
    if (!t) return;
    var r = t.getBoundingClientRect();
    showTip(t.getAttribute('data-tip'), r.left + r.width / 2, r.top + r.height / 2);
  });
  document.addEventListener('focusout', hideTip);
  window.addEventListener('scroll', hideTip, { passive: true });

  /* Explorer overlay: links that carry data-x open the explorer at that anchor */
  function openExplorer(anchor, label) {
    lastFocus = document.activeElement;
    var t = document.documentElement.getAttribute('data-theme');
    if (frame.getAttribute('data-loaded') === '1') {
      /* already open once: ask the explorer to navigate (it rewrites its own hash as the reader moves) */
      try { frame.contentWindow.postMessage({ hbmOpen: anchor || 'home', hbmTheme: t || '' }, '*'); } catch (err) { /* ignore */ }
    } else {
      frame.addEventListener('load', function () {
        frame.setAttribute('data-loaded', '1');
        try { frame.contentWindow.postMessage({ hbmTheme: t || '' }, '*'); } catch (err) { /* ignore */ }
      }, { once: true });
      frame.setAttribute('src', 'explorer.html' + (anchor && anchor !== 'home' ? '#' + anchor : ''));
    }
    where.textContent = label ? '· ' + label : '';
    xo.classList.add('on');
    document.body.classList.add('xo-open');
    document.getElementById('xo-close').focus();
  }
  function closeExplorer() {
    xo.classList.remove('on');
    document.body.classList.remove('xo-open');
    if (lastFocus && lastFocus.focus) lastFocus.focus();
  }
  document.addEventListener('click', function (e) {
    var a = e.target.closest ? e.target.closest('a[data-x], [data-go]') : null;
    if (!a) return;
    var anchor = a.getAttribute('data-x') || a.getAttribute('data-go');
    if (!anchor) return;
    e.preventDefault();
    openExplorer(anchor, (a.getAttribute('aria-label') || a.textContent || '').replace(/\s+/g, ' ').trim().slice(0, 60));
  });
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape' && xo.classList.contains('on')) closeExplorer();
    if ((e.key === 'Enter' || e.key === ' ') && e.target.matches && e.target.matches('[data-go]')) {
      e.preventDefault();
      openExplorer(e.target.getAttribute('data-go'), '');
    }
  });
  document.getElementById('xo-close').addEventListener('click', closeExplorer);
  /* The explorer's "read this in the monograph" links ask this page to close the overlay and scroll */
  window.addEventListener('message', function (e) {
    var d = e.data || {};
    if (typeof d.hbmGoto !== 'string' || !/^[A-Za-z0-9-]+$/.test(d.hbmGoto)) return;
    closeExplorer();
    var el = document.getElementById(d.hbmGoto);
    if (el) { el.scrollIntoView(); try { history.replaceState(null, '', '#' + d.hbmGoto); } catch (err) { /* ignore */ } }
  });

  /* Rail: mark the chapter and section being read */
  var links = {};
  document.querySelectorAll('.rail a[href^="#"]').forEach(function (a) { links[a.getAttribute('href').slice(1)] = a.parentElement; });
  var targets = Array.prototype.slice.call(document.querySelectorAll('main section.chapter, main section.chapter h3[id]'));
  var ticking = false;
  function spy() {
    ticking = false;
    var y = window.innerHeight * 0.3, chapter = null, section = null;
    for (var i = 0; i < targets.length; i++) {
      var el = targets[i], top = el.getBoundingClientRect().top;
      if (top > y) continue;
      if (el.tagName === 'SECTION') { chapter = el.id; section = null; } else { section = el.id; }
    }
    Object.keys(links).forEach(function (k) { links[k].classList.toggle('on', k === chapter || k === section); });
  }
  window.addEventListener('scroll', function () { if (!ticking) { ticking = true; requestAnimationFrame(spy); } }, { passive: true });
  spy();
})();
