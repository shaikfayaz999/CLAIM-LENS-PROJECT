/* ClaimLens Eye: the interface logic.
 * It only talks to the local server's JSON API (server.py) and draws what comes back. It never
 * decides a verdict itself: every number and label shown here was computed by the Python modules.
 * Server text is always inserted as text nodes (never as HTML). */
(function () {
  'use strict';
  const { $, $$, h, clear, link, looksLikeUrl, scoreColor, fmtPct, download, sleep, timeAgo, Globe } = window.CL;

  const GAUGE_LEN = 2 * Math.PI * 52;
  const STEPS = [
    { id: 'fetch', label: 'Read the target' },
    { id: 'claims', label: 'Extract claims' },
    { id: 'assume', label: 'Break into assumptions' },
    { id: 'search', label: 'Search free news sources' },
    { id: 'verify', label: 'Check the evidence' },
    { id: 'follow', label: 'Follow up open leads' },
    { id: 'done', label: 'Verdict and report' },
  ];
  const ICON = { OPEN: '•', SUPPORTED: '✓', REFUTED: '✗', UNVERIFIED: '?' };

  let S = newState();
  let health = null;
  let job = null; // { id, next }
  let pollTimer = null;
  let playToken = 0;
  let demoData = null;
  let running = false;
  let replaying = false;
  let playSkip = false;
  const els = { claims: new Map(), assump: new Map() };

  function newState() {
    return {
      input: '', demo: false, article: null, claims: [], assump: new Map(), claimOf: new Map(), children: new Map(),
      claimVerdict: {}, verdicts: {}, score: null, docs: [], queryCount: 0, rounds: [], result: null, report: '',
      globe: null, steps: {}, stepNote: {}, open: new Set(), focusClaim: null, stopReason: '',
    };
  }

  /* ------------------------------------------------------------------ api */
  async function api(path, opts) {
    const res = await fetch(path, Object.assign({ headers: { 'Content-Type': 'application/json' } }, opts || {}));
    let data = null;
    try { data = await res.json(); } catch (e) { /* not JSON */ }
    if (!res.ok) throw new Error((data && data.error) || ('Request failed (' + res.status + ')'));
    return data;
  }

  /* ------------------------------------------------------------- ticker/ui */
  function say(msg) { $('#ticker').textContent = msg; }
  function setHint(msg, kind) { const el = $('#input-hint'); el.textContent = msg; el.className = 'hint' + (kind ? ' ' + kind : ''); }

  function showBanner(text, kind, actions) {
    const b = $('#banner');
    clear(b);
    document.body.classList.toggle('has-banner', !!text);
    if (!text) { b.hidden = true; return; }
    b.className = 'banner' + (kind ? ' ' + kind : '');
    b.append(text);
    (actions || []).forEach((a) => b.append(' ', h('button', { class: 'link', type: 'button', text: a.label, onclick: a.run })));
    b.hidden = false;
  }

  /* ----------------------------------------------------------------- steps */
  function setStep(id, status, note) {
    S.steps[id] = status;
    if (note !== undefined) S.stepNote[id] = note;
    renderSteps();
  }
  function renderSteps() {
    const ol = clear($('#steps'));
    STEPS.forEach((s) => {
      const st = S.steps[s.id] || '';
      ol.append(h('li', { class: st }, h('span', { class: 'mark', 'aria-hidden': 'true' }), s.label,
        S.stepNote[s.id] ? h('small', { text: S.stepNote[s.id] }) : null));
    });
  }
  function renderRounds() {
    const box = clear($('#rounds-line'));
    S.rounds.forEach((r) => box.append(h('span', { class: 'round-pip', title: r.settled + ' assumption(s) settled in round ' + r.round },
      'R' + r.round + ' ', h('b', { text: fmtPct(r.pct) }))));
  }

  /* ----------------------------------------------------------------- score */
  function setGauge(pct, kind, threshold) {
    const fill = $('#g-fill');
    const v = Math.max(0, Math.min(100, Number(pct) || 0));
    fill.style.strokeDashoffset = String(GAUGE_LEN * (1 - v / 100));
    fill.style.stroke = { PASS: '#3ddc97', FAIL: '#ff5d6c', NOT_VERIFIED: '#ffb347', RUNNING: '#38e8ff' }[kind] || '#8da2bb';
    $('#g-pct').textContent = pct === null || pct === undefined ? '–' : fmtPct(v);
    const thr = threshold || (health && health.threshold_percent) || 70;
    $('#g-tick').setAttribute('transform', 'rotate(' + (thr * 3.6) + ' 60 60)');
    $('#gauge').setAttribute('aria-label', 'Share of claims supported: ' + fmtPct(v) + ', needs ' + fmtPct(thr));
  }
  function renderScore(final) {
    const sc = S.score;
    const badge = $('#art-status');
    if (!sc) { badge.className = 'badge'; badge.textContent = 'WAITING'; setGauge(null, '', null); return; }
    const kind = final ? sc.status : 'RUNNING';
    badge.className = 'badge ' + kind;
    badge.textContent = final ? sc.status.replace('_', ' ') : 'INVESTIGATING';
    setGauge(sc.supported_percent, kind, sc.threshold_percent);
    $('#art-reason').textContent = final ? sc.reason :
      sc.supported + ' of ' + sc.total_claims + ' claims supported so far (needs ' + fmtPct(sc.threshold_percent) + '). The result can still change.';
  }

  /* ---------------------------------------------------------------- claims */
  function claimEl(c) {
    let e = els.claims.get(c.claim_id);
    if (e) return e;
    const chip = h('span', { class: 'vchip OPEN', text: 'OPEN' });
    const head = h('button', { class: 'claim-head', type: 'button', 'aria-label': 'Focus claim ' + c.claim_id + ' on the globe', onclick: () => focusClaim(c.claim_id) },
      h('span', { class: 'claim-id', text: c.claim_id }), h('span', { class: 'claim-text', text: c.text }), chip);
    const list = h('ul', { class: 'assumptions' });
    const root = h('article', { class: 'claim', dataset: { claim: c.claim_id } }, head, list);
    e = { root, chip, list };
    els.claims.set(c.claim_id, e);
    return e;
  }

  function addClaims(claims) {
    const box = $('#claims');
    if (!S.claims.length) clear(box);
    claims.forEach((c) => {
      if (S.claims.some((x) => x.claim_id === c.claim_id)) return;
      S.claims.push(c);
      box.append(claimEl(c).root);
    });
    if (!claims.length && !S.claims.length) clear(box).append(h('p', { class: 'muted empty', text: 'No checkable factual claim was found in this text.' }));
  }

  function assumptionEl(a) {
    const row = h('button', { class: 'a-row', type: 'button', 'aria-expanded': 'false', onclick: () => toggleDetail(a.assumption_id) },
      h('span', { class: 'a-icon', text: ICON.OPEN, 'aria-hidden': 'true' }), h('span', { class: 'a-text', text: a.text }));
    const note = h('div', { class: 'a-note', hidden: true });
    const li = h('li', { class: 'a-item OPEN' + (a.parent ? ' child' : ''), dataset: { aid: a.assumption_id } }, row, note);
    els.assump.set(a.assumption_id, { li, row, note, detail: null });
    return li;
  }

  function addAssumption(a, parentId, round) {
    if (S.assump.has(a.assumption_id)) return;
    const rec = Object.assign({}, a, { status: 'OPEN', parent: parentId || null, round: round || 1 });
    S.assump.set(a.assumption_id, rec);
    S.claimOf.set(a.assumption_id, a.claim_id);
    const claim = S.claims.find((c) => c.claim_id === a.claim_id);
    if (!claim) return;
    const ce = claimEl(claim);
    const li = assumptionEl(rec);
    if (parentId && els.assump.has(parentId)) {
      // keep sub-assumptions right under their parent
      let anchor = els.assump.get(parentId).li;
      while (anchor.nextElementSibling && anchor.nextElementSibling.classList.contains('child')) anchor = anchor.nextElementSibling;
      anchor.after(li);
      const note = els.assump.get(a.assumption_id).note;
      note.hidden = false; note.textContent = 'round ' + rec.round + ' · split from ' + parentId;
    } else ce.list.append(li);
  }

  function setStatus(aid, verdict) {
    const rec = S.assump.get(aid), e = els.assump.get(aid);
    if (!rec || !e || rec.status === verdict) return;
    rec.status = verdict;
    e.li.className = 'a-item ' + verdict + (rec.parent ? ' child' : '');
    e.row.querySelector('.a-icon').textContent = ICON[verdict] || '•';
  }

  function setClaimVerdict(cid, verdict) {
    S.claimVerdict[cid] = verdict;
    const e = els.claims.get(cid);
    if (!e) return;
    e.chip.className = 'vchip ' + verdict; e.chip.textContent = verdict;
    e.root.className = 'claim ' + verdict;
  }

  function descendants(aid) {
    const out = [aid];
    (S.children.get(aid) || []).forEach((c) => out.push(...descendants(c)));
    return out;
  }
  function claimAssumptionIds(cid) {
    const ids = [];
    S.assump.forEach((a, id) => { if (a.claim_id === cid) ids.push(id); });
    return ids;
  }

  function focusClaim(cid) {
    const was = S.focusClaim === cid;
    S.focusClaim = was ? null : cid;
    els.claims.forEach((e, id) => e.root.style.boxShadow = id === S.focusClaim ? '0 0 0 1px #38e8ff, 0 0 18px rgba(56,232,255,.25)' : '');
    const ids = was ? null : claimAssumptionIds(cid);
    Globe.focusAssumptions(ids);
    if (!was && S.globe) {
      const p = (S.globe.places || []).find((pl) => (pl.assumption_ids || []).some((x) => ids.includes(x)));
      if (p) Globe.flyTo(p.lat, p.lng, 1.7);
    }
    say(was ? 'Showing all evidence on the globe.' : 'Globe focused on ' + cid + '. Click again to show everything.');
  }

  /* ----------------------------------------------------- assumption detail */
  function toggleDetail(aid) {
    const e = els.assump.get(aid);
    if (!e) return;
    const open = S.open.has(aid);
    if (open) S.open.delete(aid); else S.open.add(aid);
    e.row.setAttribute('aria-expanded', String(!open));
    renderDetail(aid);
    Globe.focusAssumptions(open ? null : descendants(aid));
  }

  function docInfo(docId) {
    const sc = S.result && (S.result.source_scores || []).find((s) => s.doc_id === docId);
    const doc = (S.result && S.result.final.docs.find((d) => d.doc_id === docId)) || S.docs.find((d) => d.doc_id === docId);
    return { doc, sc };
  }

  function renderDetail(aid) {
    const e = els.assump.get(aid);
    if (!e) return;
    if (e.detail) { e.detail.remove(); e.detail = null; }
    if (!S.open.has(aid)) return;
    const v = S.verdicts[aid];
    const box = h('div', { class: 'a-detail' });
    if (!v) box.append(h('p', { class: 'muted', text: 'Waiting for evidence about this assumption…' }));
    else {
      box.append(h('p', {}, h('b', { text: v.verdict }), ' · ', v.reason_code.replace(/_/g, ' ').toLowerCase()));
      if (v.explanation) box.append(h('p', { text: v.explanation }));
      const passages = S.result ? S.result.final.passages : null;
      if (!v.used_evidence || !v.used_evidence.length) box.append(h('p', { class: 'muted', text: 'No evidence passage was strong enough to count.' }));
      (v.used_evidence || []).forEach((u) => {
        const p = passages && passages.find((x) => x.passage_id === u.passage_id);
        const { doc, sc } = docInfo(u.doc_id);
        const cite = h('cite', {}, doc ? link(doc.url, doc.title || doc.domain) : u.doc_id,
          sc ? ' · ' + sc.domain + ' · tier ' + sc.tier + ' · score ' + sc.score : '', ' · ' + u.label.toLowerCase(), ' · origin ' + u.cluster_id);
        box.append(h('div', { class: 'quote ' + u.label },
          p ? '“' + (p.text.length > 320 ? p.text.slice(0, 320) + '…' : p.text) + '”' : 'Passage text is shown when the investigation finishes.', cite));
      });
      if (S.result) box.append(h('p', { class: 'fine', text: 'Balance ' + v.evidence_strength + ' is how lopsided the evidence is. It is not a probability.' }));
    }
    e.detail = box;
    e.li.append(box);
  }

  /* -------------------------------------------------------------- evidence */
  function renderEvidence() {
    const filter = $('#ev-filter').value;
    const box = clear($('#evidence'));
    const docs = S.docs.filter((d) => !filter || (d.assumption_ids || []).includes(filter))
      .sort((a, b) => (b.score || 0) - (a.score || 0));
    $('#n-evidence').textContent = String(S.docs.length);
    if (!docs.length) { box.append(h('p', { class: 'muted empty', text: S.docs.length ? 'No documents for this assumption.' : 'Retrieved documents are listed here with their reliability score.' })); return; }
    docs.forEach((d) => {
      const color = scoreColor(d.score);
      box.append(h('div', { class: 'doc' },
        h('span', { class: 'doc-title' }, link(d.url, d.title || d.domain)),
        h('div', { class: 'doc-meta' },
          h('span', { class: 'tier', style: { color, borderColor: color }, text: 'TIER ' + (d.tier || '?') }),
          h('span', { text: (d.label || 'unrated') + ' · ' + (d.score == null ? '–' : d.score + '/100') }),
          h('span', { class: 'bar' }, h('i', { style: { width: (d.score || 0) + '%', background: color } })),
          h('span', { text: d.domain }),
          d.provider ? h('span', { text: 'via ' + d.provider }) : null,
          d.published_date ? h('span', { text: d.published_date }) : null,
          d.rating ? h('span', { text: 'fact-check: ' + d.rating }) : null)));
    });
  }
  function refreshFilter() {
    const sel = $('#ev-filter'), keep = sel.value;
    clear(sel).append(h('option', { value: '', text: 'all assumptions' }));
    S.assump.forEach((a, id) => sel.append(h('option', { value: id }, id + ' · ' + (a.text.length > 48 ? a.text.slice(0, 48) + '…' : a.text))));
    sel.value = S.assump.has(keep) ? keep : '';
  }

  /* --------------------------------------------------------------- sources */
  function renderSources() {
    const box = clear($('#sources'));
    const rows = S.result ? S.result.source_scores.map((s) => {
      const d = S.result.final.docs.find((x) => x.doc_id === s.doc_id) || {};
      return Object.assign({ url: d.url, title: d.title }, s);
    }) : S.docs.map((d) => ({ doc_id: d.doc_id, domain: d.domain, tier: d.tier, score: d.score, label: d.label, url: d.url, title: d.title, reasons: [] }));
    if (!rows.length) { box.append(h('p', { class: 'muted empty', text: 'Source reliability and copy groups appear here.' })); return; }
    const clusterOf = new Map();
    const clusters = S.result ? S.result.final.clusters : [];
    clusters.forEach((c) => c.doc_ids.forEach((id) => clusterOf.set(id, c)));
    rows.sort((a, b) => (b.score || 0) - (a.score || 0));
    const table = h('table', {}, h('thead', {}, h('tr', {}, ['Source', 'Tier', 'Score', 'Origin'].map((t) => h('th', { text: t })))),
      h('tbody', {}, rows.map((r) => {
        const c = clusterOf.get(r.doc_id);
        const color = scoreColor(r.score);
        return h('tr', { title: (r.reasons || []).join('\n') },
          h('td', {}, link(r.url, r.domain)),
          h('td', { text: r.tier + ' · ' + r.label }),
          h('td', {}, h('div', { class: 'row' }, h('span', { text: String(r.score) }), h('span', { class: 'bar' }, h('i', { style: { width: r.score + '%', background: color } })))),
          h('td', { text: c ? c.cluster_id + (c.doc_ids.length > 1 ? ' (' + c.doc_ids.length + ' copies)' : '') : '–' }));
      })));
    box.append(table);
    if (S.result) {
      const copies = clusters.filter((c) => c.doc_ids.length > 1).length;
      box.append(h('p', { class: 'group-note', text: rows.length + ' documents from ' + clusters.length + ' independent origin(s)' + (copies ? '; ' + copies + ' origin(s) were copied or reprinted and count only once.' : '.') +
        ' Hover a row to see why it got its score. The verdict uses the tier weight; the 0-100 score is for display.' }));
    }
  }

  /* ------------------------------------------------------------- the events */
  function handle(ev) {
    switch (ev.type) {
      case 'start': {
        S.demo = !!ev.demo;
        if (S.demo) {
          showBanner('SAMPLE DATA: invented text and fictional sources, replayed from a recording. It shows what an investigation looks like. ', 'demo',
            replaying ? [{ label: 'skip to the end', run: () => { playSkip = true; } }] : []);
        }
        const isUrl = looksLikeUrl(S.input);
        setStep('fetch', isUrl ? 'active' : 'done', isUrl ? 'fetching' : 'pasted text');
        say('Investigation started.');
        break;
      }
      case 'article': {
        S.article = ev.article;
        setStep('fetch', 'done', ev.article.site_name || 'fetched');
        setHint('Fetched: ' + (ev.article.title || ev.article.url) + (ev.article.truncated ? ' (long article, cut short)' : ''), 'good');
        say('Fetched “' + (ev.article.title || ev.article.url) + '”.');
        break;
      }
      case 'round_start':
        if (ev.round === 1) setStep('claims', 'active');
        else { setStep('follow', 'active', 'round ' + ev.round); setStep('search', ''); setStep('verify', ''); }
        say('Round ' + ev.round + ': ' + ev.label + '.');
        break;
      case 'claims':
        addClaims(ev.claims);
        setStep('claims', ev.claims.length ? 'done' : 'fail', ev.claims.length + ' found');
        say(ev.claims.length + ' claim(s) extracted.');
        break;
      case 'assumptions':
        ev.assumptions.forEach((a) => addAssumption(a, null, ev.round));
        refreshFilter();
        setStep('assume', 'done', S.assump.size + ' total');
        say(ev.assumptions.length + ' new assumption(s) to test.');
        break;
      case 'queries':
        S.queryCount += ev.queries.length;
        setStep('search', 'active', S.queryCount + ' queries');
        say('Searching with ' + ev.queries.length + ' new queries across free sources…');
        break;
      case 'evidence':
        S.docs = ev.docs;
        Globe.setSources(ev.points || []);
        if (ev.round === 1) Globe.flyToData();
        renderEvidence(); renderSources();
        setStep('search', 'done', S.docs.length + ' documents');
        setStep('verify', 'active');
        say(S.docs.length + ' document(s) collected; checking what they say…');
        break;
      case 'strike': {
        setStatus(ev.assumption_id, ev.verdict);
        say((ev.verdict === 'SUPPORTED' ? '✓ settled: ' : '✗ contradicted: ') + ev.assumption_id + ' — ' + ev.text);
        break;
      }
      case 'followup': {
        const kids = (ev.sub_assumptions || []);
        if (kids.length) S.children.set(ev.parent, kids.map((k) => k.assumption_id));
        kids.forEach((k) => addAssumption(k, ev.parent, ev.round));
        const pe = els.assump.get(ev.parent);
        if (pe && kids.length) { pe.note.hidden = false; pe.note.textContent = 'split into ' + kids.length + ' narrower assumptions'; }
        refreshFilter();
        say('Following up ' + ev.parent + ': ' + (ev.queries || []).length + ' new angle(s)' + (kids.length ? ', ' + kids.length + ' sub-assumption(s)' : '') + '.');
        break;
      }
      case 'verdicts': {
        (ev.verdicts || []).forEach((v) => { S.verdicts[v.assumption_id] = v; setStatus(v.assumption_id, v.verdict); });
        (ev.claim_verdicts || []).forEach((c) => setClaimVerdict(c.claim_id, c.verdict));
        S.score = ev.article_score;
        const settled = (ev.verdicts || []).filter((v) => v.verdict !== 'UNVERIFIED').length;
        S.rounds.push({ round: ev.round, pct: ev.article_score.supported_percent, settled });
        renderRounds(); renderScore(false);
        setStep('verify', 'done', fmtPct(ev.article_score.supported_percent));
        $$('.a-detail').length && S.open.forEach(renderDetail);
        say('Round ' + ev.round + ' result: ' + fmtPct(ev.article_score.supported_percent) + ' of claims supported.');
        break;
      }
      case 'done': {
        S.result = ev.result; S.report = ev.report; S.score = ev.result.article_score; S.stopReason = ev.result.stop_reason;
        S.globe = ev.globe || null;
        ev.result.final.claim_verdicts.forEach((c) => setClaimVerdict(c.claim_id, c.verdict));
        ev.result.final.assumption_verdicts.forEach((v) => { S.verdicts[v.assumption_id] = v; setStatus(v.assumption_id, v.verdict); });
        STEPS.forEach((s) => { if (S.steps[s.id] !== 'fail') S.steps[s.id] = 'done'; });
        S.stepNote.done = S.score.status.replace('_', ' ');
        renderSteps(); renderScore(true);
        const fv = $('#final-verdict');
        fv.hidden = false; fv.textContent = 'strict verdict: ' + ev.result.final.final_verdict;
        fv.title = 'Master Prompt rule: SUPPORTED only if every claim is supported, REFUTED if any claim is contradicted, otherwise UNVERIFIED (not enough reliable evidence; it does not mean false).';
        $('#art-stop').textContent = (ev.result.rounds.length) + ' round(s). ' + ev.result.stop_reason;
        if (S.globe) {
          Globe.setSources(S.globe.points); Globe.setPlaces(S.globe.places); Globe.setArcs(S.globe.arcs); Globe.flyToData();
        }
        renderEvidence(); renderSources(); renderReport(); S.open.forEach(renderDetail);
        say('Done: ' + S.score.status.replace('_', ' ') + ' — ' + fmtPct(S.score.supported_percent) + ' of claims supported' +
          (S.globe && S.globe.unplaced_sources ? ' (' + S.globe.unplaced_sources + ' source(s) could not be placed on the globe)' : '') + '.');
        break;
      }
      case 'error':
        STEPS.forEach((s) => { if (S.steps[s.id] === 'active') S.steps[s.id] = 'fail'; });
        renderSteps();
        $('#art-status').className = 'badge'; $('#art-status').textContent = 'ERROR';
        $('#art-reason').textContent = ev.message;
        setHint(ev.message, 'bad'); say('Error: ' + ev.message);
        break;
      case 'cancelled':
        STEPS.forEach((s) => { if (S.steps[s.id] === 'active') S.steps[s.id] = ''; });
        renderSteps(); $('#art-status').className = 'badge'; $('#art-status').textContent = 'STOPPED';
        say('Stopped.');
        break;
      default: break;
    }
  }

  function renderReport() {
    $('#report').textContent = S.report || 'The text report is built from the real evidence fields when the investigation is done.';
    ['dl-txt', 'dl-json', 'copy-report'].forEach((id) => { $('#' + id).disabled = !S.report; });
  }

  /* ----------------------------------------------------------- run control */
  function resetView() {
    S = newState();
    els.claims.clear(); els.assump.clear();
    clear($('#claims')); clear($('#evidence')); clear($('#sources'));
    $('#claims').append(h('p', { class: 'muted empty', text: 'Waiting for claims…' }));
    $('#evidence').append(h('p', { class: 'muted empty', text: 'Retrieved documents are listed here with their reliability score.' }));
    $('#sources').append(h('p', { class: 'muted empty', text: 'Source reliability and copy groups appear here.' }));
    $('#n-evidence').textContent = '0'; $('#final-verdict').hidden = true; $('#art-stop').textContent = '';
    $('#art-reason').textContent = ''; refreshFilter(); renderSteps(); renderRounds(); renderScore(false); renderReport();
    Globe.clear();
  }

  function setRunning(on) {
    running = on;
    $('#btn-go').disabled = on; $('#btn-cancel').hidden = !on; $('#input').disabled = on; $('#rounds').disabled = on;
  }

  async function start() {
    const text = $('#input').value.trim();
    if (!text) { setHint('Paste an article or a URL first.', 'bad'); $('#input').focus(); return; }
    if (health && text.length > health.max_input_chars) { setHint('That is longer than ' + health.max_input_chars + ' characters. Paste a shorter part, or use a URL.', 'bad'); return; }
    stopPlayback();
    resetView(); S.input = text; showBanner('');
    setRunning(true);
    $('#art-status').className = 'badge RUNNING'; $('#art-status').textContent = 'STARTING';
    try {
      const r = await api('/api/investigate', { method: 'POST', body: JSON.stringify({ input: text, max_rounds: Number($('#rounds').value) }) });
      job = { id: r.job_id, next: 0 };
      poll(0);
    } catch (e) {
      setRunning(false); setHint(e.message, 'bad'); say('Could not start: ' + e.message); renderScore(false);
      checkHealth();
    }
  }

  async function poll(fails) {
    if (!job) return;
    try {
      const r = await api('/api/jobs/' + job.id + '?since=' + job.next);
      job.next = r.next;
      r.events.forEach(handle);
      if (['done', 'error', 'cancelled'].includes(r.status)) { finishRun(r.status); return; }
      fails = 0;
    } catch (e) {
      if (++fails >= 6) { handle({ type: 'error', message: 'Lost the connection to the local server.' }); finishRun('error'); return; }
    }
    pollTimer = setTimeout(() => poll(fails), 600);
  }

  function finishRun() { setRunning(false); job = null; clearTimeout(pollTimer); loadHistory(); }

  async function cancel() {
    if (!job) return;
    try { await api('/api/jobs/' + job.id + '/cancel', { method: 'POST', body: '{}' }); say('Stopping…'); } catch (e) { say(e.message); }
  }

  /* ---------------------------------------------------------------- replay */
  function stopPlayback() { playToken++; }
  async function play(events, delay, input) {
    stopPlayback();
    const token = playToken;
    if (running) { await cancel(); setRunning(false); clearTimeout(pollTimer); job = null; }
    resetView(); S.input = input || '';
    $('#input').value = input || '';
    playSkip = false; replaying = delay > 0;
    if (replaying) showBanner('Replaying a recording… ', 'demo', [{ label: 'skip to the end', run: () => { playSkip = true; } }]);
    else showBanner('');
    for (const ev of events) {
      if (token !== playToken) return;
      handle(ev);
      if (!playSkip && delay) await sleep(ev.type === 'strike' || ev.type === 'verdicts' ? delay * 1.4 : delay);
    }
    if (token !== playToken) return;
    replaying = false;
    showBanner(S.demo ? 'SAMPLE DATA: invented text and fictional sources, replayed from a recording.' : '', S.demo ? 'demo' : '');
  }

  async function openHistory(id) {
    try {
      const rec = await api('/api/history/' + id);
      await play(rec.events, 0, rec.input);
      say('Loaded a saved investigation (' + timeAgo(rec.summary.created) + ').');
    } catch (e) { say(e.message); }
  }

  /* -------------------------------------------------------------- history */
  async function loadHistory() {
    const ul = $('#history');
    try {
      const { items } = await api('/api/history');
      clear(ul);
      if (!items.length) { ul.append(h('li', { class: 'muted', text: 'No saved investigations yet.' })); return; }
      items.forEach((it) => {
        const color = { PASS: '#3ddc97', FAIL: '#ff5d6c', NOT_VERIFIED: '#ffb347' }[it.status] || '#8da2bb';
        ul.append(h('li', { class: 'item', tabindex: '0', role: 'button', 'aria-label': 'Open saved investigation: ' + it.input,
          onclick: () => openHistory(it.id), onkeydown: (e) => { if (e.key === 'Enter') openHistory(it.id); } },
          h('span', { class: 'h-text', text: it.input }),
          h('button', { class: 'h-del', type: 'button', title: 'Delete', 'aria-label': 'Delete this saved investigation',
            onclick: async (e) => { e.stopPropagation(); if (confirm('Delete this saved investigation?')) { await api('/api/history/' + it.id, { method: 'DELETE' }).catch(() => {}); loadHistory(); } } }, '×'),
          h('span', { class: 'h-meta' }, h('b', { style: { color }, text: (it.status || '?').replace('_', ' ') }), ' · ' + fmtPct(it.supported_percent) + ' of ' + it.claims + ' claims · ' + timeAgo(it.created))));
      });
    } catch (e) { clear(ul).append(h('li', { class: 'muted', text: 'History is unavailable: ' + e.message })); }
  }

  /* ---------------------------------------------------------- health/chips */
  async function checkHealth() {
    try {
      health = await api('/api/health');
    } catch (e) { health = null; showBanner('Cannot reach the local server. Start it with: python server.py', ''); return; }
    const chips = clear($('#chips'));
    const chip = (on, text, title) => chips.append(h('span', { class: 'chip ' + (on ? 'on' : 'off'), title: title || '', text }));
    chip(health.llm_configured, health.llm_configured ? 'LLM · ' + (health.llm_model || '') : 'LLM not set', 'Set HF_TOKEN and LLM_MODEL in .env');
    chip(health.tavily, 'Tavily', 'Set TAVILY_API_KEY in .env');
    chip(health.factcheck, 'Fact-check', 'Optional: GOOGLE_FACTCHECK_API_KEY');
    chip(health.gdelt, 'GDELT', 'Free global news index, no key');
    chip(health.rss, 'RSS · ' + health.rss_feeds + ' feeds', 'Free publisher feeds, no key');
    const missing = [];
    if (!health.llm_configured) missing.push('LLM (HF_TOKEN, LLM_MODEL)');
    if (!health.search_ready) missing.push('a search source');
    if (missing.length && !S.demo && !running) {
      showBanner('Live runs need ' + missing.join(' and ') + ' in .env. Without them everything comes out UNVERIFIED. ', '',
        [{ label: 'Try a sample run', run: openSamples }]);
    }
    const sel = $('#rounds');
    if (health.max_rounds_default) sel.value = String(Math.min(5, health.max_rounds_default));
  }

  /* ---------------------------------------------------------------- modals */
  function openModal(nodes) {
    const m = $('#modal');
    clear($('#modal-content')).append(...nodes);
    m.hidden = false; $('#modal-close').focus();
  }
  function closeModal() { $('#modal').hidden = true; }

  async function openSamples() {
    try { if (!demoData) demoData = await api('/api/demo'); } catch (e) { openModal([h('h2', { id: 'modal-title', text: 'Sample runs' }), h('p', { text: e.message })]); return; }
    openModal([h('h2', { id: 'modal-title', text: 'Sample runs' }),
      h('p', { text: demoData.notice }),
      h('div', { class: 'sample-list' }, demoData.samples.map((s) => h('button', { class: 'btn', type: 'button',
        onclick: () => { closeModal(); play(s.events, 380, s.input); } }, s.title, h('small', { text: 'Replays a recorded investigation step by step.' }))))]);
  }

  function openHelp() {
    const thr = health ? health.threshold_percent : 70;
    openModal([
      h('h2', { id: 'modal-title', text: 'How ClaimLens Eye works' }),
      h('p', { text: 'It checks claims against real evidence instead of judging writing style. Paste an article or a URL and it investigates like a detective:' }),
      h('ol', {}, [
        'Extract the checkable factual claims.', 'Break each claim into small assumptions that must all be true.',
        'Search several free sources (GDELT, publisher RSS feeds, plus Tavily and Google Fact Check when you have keys).',
        'Rank the passages, and let an NLI model say whether each supports or contradicts the assumption.',
        'Score every source for reliability (0 to 100, from its tier), and collapse copied or reprinted stories into one origin.',
        'Strike off the assumptions the evidence settles. Follow up the open ones with new queries and narrower sub-assumptions, for up to the number of rounds you choose.',
      ].map((t) => h('li', { text: t }))),
      h('h3', { text: 'Reading the result' }),
      h('ul', {}, [
        'The gauge is the share of claims that are SUPPORTED. An article passes at ' + thr + '% or more, unless a claim is REFUTED, which fails it. It is a share of claims, not the probability that the article is true.',
        'UNVERIFIED means there was not enough reliable evidence. It never means false.',
        'The strict verdict follows the original rule: SUPPORTED only if every claim is supported.',
        'Source scores come from tiers (government 1 … weak 4). Tier decides the verdict weight; the 0-100 score is for display.',
        'Click a claim to focus its evidence on the globe, or an assumption to see the exact quotes behind its verdict.',
      ].map((t) => h('li', { text: t }))),
      h('h3', { text: 'Privacy and limits' }),
      h('p', { text: 'The server runs on this computer only. The claim text is sent to the search sources and to the LLM you configured. Sample runs are recordings with invented data. The globe places sources by their country and claims by places they mention; it is a display aid.' }),
      h('p', {}, h('kbd', { text: 'Ctrl' }), '+', h('kbd', { text: 'Enter' }), ' starts an investigation. ', h('kbd', { text: 'Esc' }), ' closes this window.'),
    ]);
  }

  /* ------------------------------------------------------------------ init */
  function bind() {
    $('#btn-go').addEventListener('click', start);
    $('#btn-cancel').addEventListener('click', cancel);
    $('#btn-sample').addEventListener('click', openSamples);
    $('#btn-help').addEventListener('click', openHelp);
    $('#modal-close').addEventListener('click', closeModal);
    $('#modal').addEventListener('click', (e) => { if (e.target.id === 'modal') closeModal(); });
    $('#btn-refresh-history').addEventListener('click', loadHistory);
    $('#ev-filter').addEventListener('change', renderEvidence);
    $('#input').addEventListener('keydown', (e) => { if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); start(); } });
    $('#input').addEventListener('input', () => {
      const v = $('#input').value.trim();
      if (!v) setHint('Text or a URL. Press Ctrl+Enter to start.');
      else if (looksLikeUrl(v)) setHint('URL detected: the page will be fetched and its article text extracted.', 'good');
      else if (health && v.length > health.max_input_chars) setHint(v.length + ' characters is over the ' + health.max_input_chars + ' limit.', 'bad');
      else setHint(v.length.toLocaleString() + ' characters. Press Ctrl+Enter to start.');
    });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeModal(); });
    $$('.tab').forEach((t) => {
      t.addEventListener('click', () => selectTab(t.dataset.tab));
      t.addEventListener('keydown', (e) => {
        const tabs = $$('.tab'), i = tabs.indexOf(t);
        if (e.key === 'ArrowRight') { tabs[(i + 1) % tabs.length].focus(); selectTab(tabs[(i + 1) % tabs.length].dataset.tab); }
        if (e.key === 'ArrowLeft') { tabs[(i + tabs.length - 1) % tabs.length].focus(); selectTab(tabs[(i + tabs.length - 1) % tabs.length].dataset.tab); }
      });
    });
    $('#dl-txt').addEventListener('click', () => download('claimlens-report.txt', S.report));
    $('#dl-json').addEventListener('click', () => download('claimlens-result.json', JSON.stringify(S.result, null, 2), 'application/json'));
    $('#copy-report').addEventListener('click', async () => {
      try { await navigator.clipboard.writeText(S.report); say('Report copied.'); } catch (e) { say('Copy is not allowed here; use Download instead.'); }
    });
    [['t-rotate', (on) => Globe.rotate(on)], ['t-sources', (on) => Globe.show('sources', on)],
      ['t-arcs', (on) => Globe.show('arcs', on)], ['t-places', (on) => Globe.show('places', on)]]
      .forEach(([id, fn]) => $('#' + id).addEventListener('change', (e) => fn(e.target.checked)));
  }

  function selectTab(name) {
    $$('.tab').forEach((t) => { const on = t.dataset.tab === name; t.classList.toggle('active', on); t.setAttribute('aria-selected', String(on)); });
    $$('.tabpane').forEach((p) => p.classList.toggle('active', p.id === 'pane-' + name));
  }

  function init() {
    bind(); renderSteps(); renderScore(false); renderReport();
    const note = $('#globe-note');
    const ok = Globe.init($('#globe'), (msg) => { note.textContent = msg; note.hidden = false; });
    if (!ok && !note.hidden) { /* message already shown */ }
    checkHealth().then(loadHistory);
    // a link like  /?url=https://example.com/story  pre-fills the target
    const q = new URLSearchParams(location.search).get('url');
    if (q) { $('#input').value = q; $('#input').dispatchEvent(new Event('input')); }
  }
  window.CL.app = { handle, state: () => S };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
