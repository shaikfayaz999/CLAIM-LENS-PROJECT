/* Small DOM + formatting helpers shared by globe.js and app.js. No frameworks, no network. */
(function () {
  'use strict';

  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));

  /** Build an element. Text goes in as text nodes only, so nothing from the server is ever parsed as HTML. */
  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === 'class') el.className = v;
      else if (k === 'text') el.textContent = v;
      else if (k === 'dataset') Object.assign(el.dataset, v);
      else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
      else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? '' : String(v));
    }
    for (const kid of kids.flat(Infinity)) {
      if (kid === null || kid === undefined || kid === false) continue;
      el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return el;
  }

  function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); return el; }

  /** Only http(s) links are ever made clickable. */
  function safeUrl(u) {
    try {
      const x = new URL(String(u));
      return x.protocol === 'http:' || x.protocol === 'https:' ? x.href : null;
    } catch (e) { return null; }
  }

  function link(url, text) {
    const href = safeUrl(url);
    return href ? h('a', { href, target: '_blank', rel: 'noopener noreferrer', text: text || href }) : h('span', { text: text || String(url || '') });
  }

  function looksLikeUrl(s) {
    const t = String(s || '').trim();
    return /^https?:\/\/\S+$/i.test(t);
  }

  /** Colour for a 0-100 reliability score (same bands as the legend). */
  function scoreColor(score) {
    if (score === null || score === undefined) return '#8da2bb';
    if (score >= 85) return '#38e8ff';
    if (score >= 65) return '#3ddc97';
    if (score >= 45) return '#ffd166';
    return '#ff8a5c';
  }

  function fmtPct(x) {
    if (x === null || x === undefined || Number.isNaN(Number(x))) return '–';
    const n = Number(x);
    return (Number.isInteger(n) ? n : n.toFixed(1)) + '%';
  }

  function download(filename, text, type) {
    const blob = new Blob([text], { type: type || 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = h('a', { href: url, download: filename });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }

  function timeAgo(iso) {
    const t = Date.parse(iso);
    if (Number.isNaN(t)) return '';
    const s = Math.max(0, (Date.now() - t) / 1000);
    if (s < 60) return 'just now';
    if (s < 3600) return Math.floor(s / 60) + ' min ago';
    if (s < 86400) return Math.floor(s / 3600) + ' h ago';
    return Math.floor(s / 86400) + ' d ago';
  }

  window.CL = { $, $$, h, clear, safeUrl, link, looksLikeUrl, scoreColor, fmtPct, download, sleep, timeAgo };
})();
