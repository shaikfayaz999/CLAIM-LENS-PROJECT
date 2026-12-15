/* The 3D globe (globe.gl, vendored). Display only: it draws what the server's geo layer says.
 *   sources      = points where evidence came from, coloured by reliability score
 *   places       = pulsing rings + labels where the claims say things happened
 *   arcs         = source country -> claim place, green supports / red contradicts / grey neutral
 * If WebGL or the library is unavailable, every method becomes a harmless no-op. */
(function () {
  'use strict';
  const { scoreColor } = window.CL;

  const ARC_COLOURS = { supports: '#3ddc97', contradicts: '#ff5d6c', neutral: '#8da2bb' };
  const state = { g: null, ok: false, sources: [], places: [], arcs: [], show: { sources: true, arcs: true, places: true }, focus: null };

  function esc(s) { return String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])); }

  function webglAvailable() {
    try {
      const c = document.createElement('canvas');
      return !!(window.WebGLRenderingContext && (c.getContext('webgl') || c.getContext('experimental-webgl')));
    } catch (e) { return false; }
  }

  function arcKind(a) { return ARC_COLOURS[a.kind] ? a.kind : 'neutral'; }
  function matchesFocus(item) {
    if (!state.focus) return true;
    return (item.assumption_ids || []).some((id) => state.focus.has(id));
  }

  function refresh() {
    const g = state.g;
    if (!state.ok) return;
    g.pointsData(state.show.sources ? state.sources : []);
    g.ringsData(state.show.places ? state.places : []);
    g.labelsData(state.show.places ? state.places : []);
    g.arcsData(state.show.arcs ? state.arcs : []);
  }

  function init(el, onNote) {
    if (typeof window.Globe !== 'function' || !webglAvailable()) {
      onNote && onNote('The 3D globe needs WebGL, which is not available in this browser. Everything else works normally.');
      return false;
    }
    try {
      const g = window.Globe({ animateIn: true, rendererConfig: { antialias: true, alpha: true, powerPreference: 'high-performance' } })(el)
        .backgroundColor('rgba(0,0,0,0)')
        .showAtmosphere(true).atmosphereColor('#38e8ff').atmosphereAltitude(0.2)
        .width(el.clientWidth || window.innerWidth).height(el.clientHeight || window.innerHeight)
        // sources
        .pointLat('lat').pointLng('lng')
        .pointColor((d) => scoreColor(d.avg_score))
        .pointAltitude((d) => 0.04 + Math.min(d.count, 6) * 0.03)
        .pointRadius((d) => 0.45 + Math.min(d.count, 6) * 0.08)
        .pointResolution(10)
        .pointLabel((d) => '<div class="gtip"><b>' + esc(d.country) + '</b><br>' + d.count + ' source' + (d.count === 1 ? '' : 's') +
          ' · avg score ' + esc(d.avg_score) + ' · best tier ' + esc(d.best_tier) + '<br>' + (d.domains || []).slice(0, 4).map(esc).join('<br>') + '</div>')
        // claim places
        .ringLat('lat').ringLng('lng')
        .ringColor(() => (t) => 'rgba(56,232,255,' + (1 - t) + ')')
        .ringMaxRadius(5).ringPropagationSpeed(2.2).ringRepeatPeriod(1400)
        .labelLat('lat').labelLng('lng').labelText('name').labelSize(1.15).labelDotRadius(0.4)
        .labelColor(() => '#ffffff').labelResolution(2).labelAltitude(0.03)
        // evidence arcs
        .arcStartLat((a) => a.from.lat).arcStartLng((a) => a.from.lng)
        .arcEndLat((a) => a.to.lat).arcEndLng((a) => a.to.lng)
        .arcColor((a) => {
          const base = ARC_COLOURS[arcKind(a)];
          return matchesFocus(a) ? [base, base] : ['rgba(141,162,187,0.12)', 'rgba(141,162,187,0.12)'];
        })
        .arcStroke((a) => (matchesFocus(a) ? 0.3 + Math.min(a.count, 5) * 0.12 : 0.1))
        .arcDashLength(0.45).arcDashGap(0.25).arcDashAnimateTime(2600).arcAltitudeAutoScale(0.22)
        .arcLabel((a) => '<div class="gtip"><b>' + esc(a.label) + '</b> · ' + a.count + ' document' + (a.count === 1 ? '' : 's') + '<br>' +
          esc(a.from.country) + ' → ' + esc(a.to.name) + '</div>');

      // Country shapes as a hex-dot map (no image downloads needed).
      const mat = g.globeMaterial();
      mat.color.set('#06101f'); mat.emissive.set('#05142b'); mat.emissiveIntensity = 0.7; mat.shininess = 0.2;
      g.controls().autoRotate = true;
      g.controls().autoRotateSpeed = 0.35;
      g.controls().enableDamping = true;
      g.pointOfView({ lat: 22, lng: 40, altitude: 2.6 }, 0);

      fetch('/static/vendor/countries-110m.json').then((r) => r.json()).then((topo) => {
        // The hexagon library cannot fill a few shapes (found by testing: North Korea). Those are
        // drawn as plain filled polygons instead, so the map has no gap.
        const all = window.topojson.feature(topo, topo.objects.countries).features;
        const NO_HEX = new Set(['408']);
        g.hexPolygonsData(all.filter((f) => !NO_HEX.has(String(f.id)))).hexPolygonResolution(3).hexPolygonMargin(0.55)
          .hexPolygonColor(() => 'rgba(70,150,210,0.55)').hexPolygonAltitude(0.004);
        g.polygonsData(all.filter((f) => NO_HEX.has(String(f.id)))).polygonCapColor(() => 'rgba(70,150,210,0.35)')
          .polygonSideColor(() => 'rgba(0,0,0,0)').polygonStrokeColor(() => 'rgba(70,150,210,0.6)').polygonAltitude(0.004);
      }).catch(() => onNote && onNote('Map outlines could not be loaded; the globe still shows evidence.'));

      window.addEventListener('resize', () => g.width(el.clientWidth || window.innerWidth).height(el.clientHeight || window.innerHeight));
      state.g = g; state.ok = true;
      return true;
    } catch (e) {
      console.warn('globe init failed', e);
      onNote && onNote('The 3D globe could not start (' + e.message + '). Everything else works normally.');
      return false;
    }
  }

  const Globe = {
    init,
    get available() { return state.ok; },
    setSources(points) { state.sources = points || []; refresh(); },
    setPlaces(places) { state.places = places || []; refresh(); },
    setArcs(arcs) { state.arcs = arcs || []; refresh(); },
    clear() { state.sources = []; state.places = []; state.arcs = []; state.focus = null; refresh(); },
    show(layer, on) { state.show[layer] = !!on; refresh(); },
    rotate(on) { if (state.ok) state.g.controls().autoRotate = !!on; },
    /** Dim every arc that is not about these assumptions (null = show all). */
    focusAssumptions(ids) {
      state.focus = ids && ids.length ? new Set(ids) : null;
      if (state.ok) { state.g.arcsData([]); state.g.arcsData(state.show.arcs ? state.arcs : []); }
    },
    flyTo(lat, lng, altitude) {
      if (state.ok && Number.isFinite(lat) && Number.isFinite(lng)) state.g.pointOfView({ lat, lng, altitude: altitude || 1.9 }, 1400);
    },
    /** Turn the camera toward the middle of whatever points are on the globe. */
    flyToData() {
      const pts = state.places.length ? state.places : state.sources;
      if (!pts.length) return;
      const lat = pts.reduce((s, p) => s + p.lat, 0) / pts.length;
      let lng = pts.reduce((s, p) => s + p.lng, 0) / pts.length;
      if (pts.length > 1 && Math.max(...pts.map((p) => p.lng)) - Math.min(...pts.map((p) => p.lng)) > 180) lng = 40; // wraps the dateline
      this.flyTo(lat, lng, pts.length > 1 ? 2.4 : 1.8);
    },
  };
  window.CL.Globe = Globe;
})();
