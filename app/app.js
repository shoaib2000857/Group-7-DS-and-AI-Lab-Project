/* TerraWatch Mission-Control Workbench Frontend Controller (Zero External Dependencies) */
'use strict';

const state = {
  lastReq: { pair_file: 'test_000032.png' },
  lastData: null,
  meta: null,
  wipePct: 50,
  overlayOpacity: 72,
  zoomLevel: 1,
  uploadT1B64: null,
  uploadT2B64: null,
  uploadT1Name: '',
  uploadT2Name: '',
};

const $ = (id) => document.getElementById(id);

function showToast(msg) {
  const el = $('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.remove('show'), 2600);
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function setSpinner(active) {
  $('spinner').classList.toggle('active', Boolean(active));
}

function setWipe(pct) {
  const val = Math.max(0, Math.min(100, Number(pct)));
  state.wipePct = val;
  $('wipeSlider').value = String(val);
  $('wipeVal').textContent = `${Math.round(val)}%`;
  $('cmpRightWrap').style.clipPath = `inset(0 0 0 ${val}%)`;
  $('cmpLine').style.left = `${val}%`;
  $('cmpHandle').style.left = `${val}%`;
}

function setOverlayOpacity(pct) {
  const val = Math.max(0, Math.min(100, Number(pct)));
  state.overlayOpacity = val;
  const alpha = (val / 100).toFixed(2);
  $('opacitySlider').value = String(val);
  $('opacityVal').textContent = `${Math.round(val)}%`;
  $('cmpRightOverlay').style.opacity = alpha;
  $('zoomImgOverlay').style.opacity = alpha;
  $('cmpRightTag').textContent = val > 0 ? `T2 + Mask (${Math.round(val)}%)` : 'T2 (Raw After)';
}

function switchView(viewName) {
  document.querySelectorAll('.tab-bar [data-view]').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.view === viewName);
  });
  document.querySelectorAll('.inspector-view').forEach((pane) => {
    pane.classList.toggle('active', pane.id === `view-${viewName}`);
  });
}

function setZoomLevel(z) {
  state.zoomLevel = Number(z) || 1;
  document.querySelectorAll('[data-zoom]').forEach((btn) => {
    btn.classList.toggle('active', Number(btn.dataset.zoom) === state.zoomLevel);
  });
  applyZoomTransform(50, 50);
}

function applyZoomTransform(oxPct, oyPct) {
  const z = state.zoomLevel;
  ['zoomImgT1', 'zoomImgT2', 'zoomImgOverlay'].forEach((id) => {
    const img = $(id);
    if (!img) return;
    img.style.transformOrigin = `${oxPct}% ${oyPct}%`;
    img.style.transform = `scale(${z})`;
  });
}

function bindInteractiveStage() {
  const stage = $('compareStage');
  let dragging = false;

  const updateFromEvent = (ev) => {
    const rect = stage.getBoundingClientRect();
    const clientX = ev.touches ? ev.touches[0].clientX : ev.clientX;
    const pct = ((clientX - rect.left) / Math.max(1, rect.width)) * 100;
    setWipe(pct);
  };

  stage.addEventListener('pointerdown', (ev) => {
    dragging = true;
    stage.setPointerCapture(ev.pointerId);
    updateFromEvent(ev);
  });
  stage.addEventListener('pointermove', (ev) => {
    if (dragging) updateFromEvent(ev);
  });
  stage.addEventListener('pointerup', () => { dragging = false; });
  stage.addEventListener('pointercancel', () => { dragging = false; });

  $('wipeSlider').addEventListener('input', (ev) => setWipe(ev.target.value));
  $('opacitySlider').addEventListener('input', (ev) => setOverlayOpacity(ev.target.value));

  document.querySelectorAll('[data-view]').forEach((btn) => {
    btn.addEventListener('click', () => switchView(btn.dataset.view));
  });

  document.querySelectorAll('[data-zoom]').forEach((btn) => {
    btn.addEventListener('click', () => setZoomLevel(btn.dataset.zoom));
  });

  ['zoomPaneT1', 'zoomPaneT2'].forEach((id) => {
    const pane = $(id);
    pane.addEventListener('mousemove', (ev) => {
      if (state.zoomLevel <= 1) return;
      const r = pane.getBoundingClientRect();
      const xPct = Math.max(0, Math.min(100, ((ev.clientX - r.left) / r.width) * 100));
      const yPct = Math.max(0, Math.min(100, ((ev.clientY - r.top) / r.height) * 100));
      applyZoomTransform(xPct, yPct);
    });
    pane.addEventListener('mouseleave', () => applyZoomTransform(50, 50));
  });
}

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

function bindDropZone(zoneId, inputId, previewId, nameId, slot) {
  const zone = $(zoneId);
  const input = $(inputId);

  const handleFile = async (file) => {
    if (!file) return;
    const b64 = await readFileAsDataUrl(file);
    if (slot === 't1') {
      state.uploadT1B64 = b64;
      state.uploadT1Name = file.name;
    } else {
      state.uploadT2B64 = b64;
      state.uploadT2Name = file.name;
    }
    const prev = $(previewId);
    prev.src = b64;
    prev.style.display = 'block';
    $(nameId).textContent = file.name;
  };

  input.addEventListener('change', (ev) => handleFile(ev.target.files[0]));
  zone.addEventListener('dragover', (ev) => {
    ev.preventDefault();
    zone.classList.add('dragover');
  });
  zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
  zone.addEventListener('drop', (ev) => {
    ev.preventDefault();
    zone.classList.remove('dragover');
    const file = ev.dataTransfer.files[0];
    if (file) handleFile(file);
  });
}

function renderHardwareBadges(meta) {
  const hw = meta.hardware || {};
  const backend = (hw.selected_backend || 'replay').toUpperCase();
  const modeLabel = meta.mode === 'live_neural'
    ? `LIVE ${backend}`
    : (meta.mode === 'detector_only_hybrid' ? `HYBRID ${backend}` : 'SAMPLE-REPLAY');
  const devShort = hw.device_name || meta.gpu || 'CPU';
  $('hwText').textContent = `${modeLabel} · ${devShort}`;
  $('hwDot').classList.toggle('replay', meta.mode !== 'live_neural');
  $('shaBadge').textContent = `D03 ${meta.det_sha12} · C06 ${meta.cap_sha12}`;
}

function renderShowcaseCards(showcase) {
  const grid = $('showcaseGrid');
  grid.innerHTML = '';
  showcase.forEach((s, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'showcase-card' + (idx === 0 ? ' active' : '');
    btn.dataset.file = s.file;
    btn.title = s.title;
    const hint = s.outcome_hint || 'accept';
    btn.innerHTML = `
      <div class="showcase-top">
        <span class="showcase-id">${escapeHtml(s.file.replace('.png', ''))}</span>
        <span class="tag-chip ${escapeHtml(hint)}">${escapeHtml(s.tag)}</span>
      </div>
      <div class="showcase-title">${escapeHtml(s.title)}</div>
    `;
    btn.addEventListener('click', () => {
      document.querySelectorAll('.showcase-card').forEach((x) => x.classList.remove('active'));
      btn.classList.add('active');
      state.lastReq = { pair_file: s.file };
      runAnalyze();
    });
    grid.appendChild(btn);
  });
}

function renderAdvisories(advisories) {
  const stack = $('advisoryStack');
  stack.innerHTML = '';
  (advisories || []).forEach((adv) => {
    const div = document.createElement('div');
    const sev = adv.severity === 'warning' ? 'warning' : 'info';
    div.className = `advisory-banner ${sev}`;
    div.innerHTML = `
      <div class="adv-icon" aria-hidden="true">${sev === 'warning' ? '&#9888;' : '&#9432;'}</div>
      <div>
        <div class="adv-title">${escapeHtml(adv.title)}</div>
        <div class="adv-msg">${escapeHtml(adv.message)}</div>
      </div>
    `;
    stack.appendChild(div);
  });
}

function renderClaims(claims) {
  const container = $('claimsContainer');
  container.innerHTML = '';
  $('claimCount').textContent = `${claims.length} atomic claim${claims.length === 1 ? '' : 's'}`;

  claims.forEach((c, idx) => {
    const dec = c.decision || {};
    const out = dec.outcome || 'defer';
    const probs = dec.probabilities || {};
    const pA = Math.max(0, Math.min(100, (probs.accept || 0) * 100));
    const pD = Math.max(0, Math.min(100, (probs.defer || 0) * 100));
    const pR = Math.max(0, Math.min(100, (probs.reject || 0) * 100));
    const w = c.witness || {};
    const ms = c.mask_summary || {};
    const triggers = c.triggers || [];

    const card = document.createElement('div');
    card.className = 'claim-card';
    card.innerHTML = `
      <div class="claim-header">
        <div class="claim-span">Claim ${idx + 1}: &ldquo;${escapeHtml(c.source_span)}&rdquo;</div>
        <span class="verdict-pill ${escapeHtml(out)}">${escapeHtml(out)}</span>
      </div>
      <div class="route-row">
        <span class="chip route">${escapeHtml(dec.route_reason || 'mask_first')}</span>
        <span class="chip">obj=${escapeHtml(c.object || 'scene')}</span>
        <span class="chip">act=${escapeHtml(c.action || 'unknown')}</span>
        ${c.location ? `<span class="chip">loc=${escapeHtml(JSON.stringify(c.location))}</span>` : ''}
        ${c.quantity ? `<span class="chip">qty=${escapeHtml(c.quantity)}</span>` : ''}
        <span class="chip">mask_only=${escapeHtml(c.mask_only_decision)}</span>
        <span class="chip">cls_px=${ms.class_change_pixels ?? 0}</span>
        <span class="chip">vlm=${dec.vlm_triggered ? 'escalated' : 'bypassed'}</span>
        ${triggers.map((t) => `<span class="chip trigger">${escapeHtml(t)}</span>`).join('')}
      </div>
      <div class="prob-grid">
        <div class="prob-cell">
          <div class="prob-head"><span>P(Accept)</span><span>${pA.toFixed(1)}%</span></div>
          <div class="prob-track"><div class="prob-fill accept" style="width:${pA.toFixed(1)}%"></div></div>
        </div>
        <div class="prob-cell">
          <div class="prob-head"><span>P(Defer)</span><span>${pD.toFixed(1)}%</span></div>
          <div class="prob-track"><div class="prob-fill defer" style="width:${pD.toFixed(1)}%"></div></div>
        </div>
        <div class="prob-cell">
          <div class="prob-head"><span>P(Reject)</span><span>${pR.toFixed(1)}%</span></div>
          <div class="prob-track"><div class="prob-fill reject" style="width:${pR.toFixed(1)}%"></div></div>
        </div>
      </div>
      <div class="witness-box">
        <div class="crop-pair">
          <figure class="crop-figure">
            <img src="${c.crop_t1_b64}" alt="Stage C T1 crop" />
            <figcaption>T1 Crop</figcaption>
          </figure>
          <figure class="crop-figure">
            <img src="${c.crop_t2_b64}" alt="Stage C T2 crop" />
            <figcaption>T2 Crop</figcaption>
          </figure>
        </div>
        <div>
          <div class="witness-metrics">
            <span class="w-stat">visible=${String(w.visible_change)}</span>
            <span class="w-stat">PMR=${w.pmr ?? 0}</span>
            <span class="w-stat">&Delta;Lab=${w.lab_delta ?? 0}</span>
            <span class="w-stat">rect=${w.rectilinearity ?? 0}</span>
            <span class="w-stat">SSIM=${w.ssim_score ?? 0}</span>
            ${(w.quality_flags || []).map((f) => `<span class="chip">${escapeHtml(f)}</span>`).join('')}
          </div>
          <div class="witness-obs">${escapeHtml(w.observations || '')}</div>
        </div>
      </div>
    `;
    container.appendChild(card);
  });
}

function renderResult(d) {
  const t = d.telemetry || {};
  $('kDet').textContent = `${t.stage_a_ms ?? t.det_ms ?? 0} ms`;
  $('kDetSub').textContent = d.mode === 'live_neural' ? `Live (${t.device})` : (d.mode === 'opencv_fallback_custom' ? 'OpenCV Fallback' : 'Trace Mask Replay');
  $('kCap').textContent = `${t.stage_b_ms ?? t.cap_ms ?? 0} ms`;
  $('kKernel').textContent = t.kernel_mode || 'opencv_hybrid_replay';
  $('kStageC').textContent = `${t.stage_c_ms ?? 0} ms`;
  $('kTot').textContent = `${t.total_ms ?? 0} ms`;
  $('kStageD').textContent = `Stage D Gate: ${t.stage_d_ms ?? 0} ms`;
  $('kArea').textContent = `${t.changed_pct ?? 0}%`;
  $('kPx').textContent = `${t.changed_px ?? 0} px · ${t.changed_m2 ?? 0} m² (B:${t.bldg_px ?? 0} R:${t.road_px ?? 0})`;
  $('telemetryModeLabel').textContent = `Mode: ${d.mode} · 0.5m GSD`;

  const verd = $('kVerd');
  const out = (d.overall_outcome || 'defer').toLowerCase();
  verd.textContent = out.toUpperCase();
  verd.style.color = out === 'accept' ? '#4ade80' : (out === 'reject' ? '#f87171' : '#fbbf24');
  $('kPair').textContent = `${d.pair_id} (${d.perturbation})`;

  const pill = $('overallPill');
  pill.className = `verdict-pill ${out}`;
  pill.textContent = `OVERALL: ${out.toUpperCase()}`;

  // Images across all 3 views
  $('cmpLeft').src = d.images.t1_b64;
  $('cmpRightBase').src = d.images.t2_b64;
  $('cmpRightOverlay').src = d.images.overlay_rgba_b64 || d.images.overlay_b64;

  $('imgT1').src = d.images.t1_b64;
  $('imgT2').src = d.images.t2_b64;
  $('imgOverlay').src = d.images.overlay_b64;
  $('imgMask').src = d.images.mask_b64;

  $('zoomImgT1').src = d.images.t1_b64;
  $('zoomImgT2').src = d.images.t2_b64;
  $('zoomImgOverlay').src = d.images.overlay_rgba_b64 || d.images.overlay_b64;

  setOverlayOpacity(state.overlayOpacity);

  $('genCap').textContent = `"${d.generated_caption}"`;
  $('verDesc').textContent = d.verified_description;

  renderAdvisories(d.operational_advisories || []);
  renderClaims(d.claims || []);

  // Ground Truth drawer
  const gtCard = $('gtCard');
  const gtDrawer = $('gtDrawer');
  gtDrawer.classList.remove('open');
  $('btnToggleGT').textContent = 'Reveal Ground Truth';

  if (d.ground_truth) {
    gtCard.style.display = 'block';
    $('gtMaskImg').src = d.ground_truth.mask_b64;
    $('gtOverImg').src = d.ground_truth.overlay_b64;
    const m = d.ground_truth.metrics || {};
    $('gtMetrics').innerHTML =
      `Change mIoU: <b>${m.change_miou}%</b> · Binary F1: <b>${m.binary_f1}%</b><br/>` +
      `Road IoU: ${m.road_iou ?? 'n/a'}% · Bldg IoU: ${m.bldg_iou ?? 'n/a'}%<br/>` +
      `GT Pixels: Bldg ${m.gt_bldg_px} px · Road ${m.gt_road_px} px`;
    const ul = $('gtCaps');
    ul.innerHTML = '';
    (d.ground_truth.reference_captions || []).forEach((cap) => {
      const li = document.createElement('li');
      li.textContent = cap;
      ul.appendChild(li);
    });
  } else {
    gtCard.style.display = 'none';
  }
}

async function runAnalyze() {
  setSpinner(true);
  try {
    const payload = {
      ...state.lastReq,
      perturbation: $('pertSelect').value || 'clean',
    };
    const resp = await fetch('/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) {
      showToast(data.detail || data.error || 'Analysis failed');
      return;
    }
    state.lastData = data;
    renderResult(data);
  } catch (err) {
    showToast(`Request error: ${err.message}`);
  } finally {
    setSpinner(false);
  }
}

async function loadReviews() {
  try {
    const resp = await fetch('/api/reviews');
    const rows = await resp.json();
    const list = $('auditList');
    if (!rows.length) {
      list.innerHTML = '<div class="card-subtitle">No analyst audit entries recorded yet.</div>';
      return;
    }
    list.innerHTML = rows.map((r) => `
      <div class="audit-entry">
        <div>
          <strong>${escapeHtml(r.reviewer)}</strong> ·
          <code>${escapeHtml(r.pair_id)}</code> ·
          model=<strong>${escapeHtml(r.model_verdict)}</strong> &rarr;
          <strong>${escapeHtml(r.human_action)}</strong>
          ${r.notes ? `<div class="card-subtitle">${escapeHtml(r.notes)}</div>` : ''}
        </div>
        <span class="audit-ts">${escapeHtml(r.ts)}</span>
      </div>
    `).join('');
  } catch (err) {
    $('auditList').innerHTML = `<div class="card-subtitle">Unable to load audit log: ${escapeHtml(err.message)}</div>`;
  }
}

async function submitReview() {
  if (!state.lastData) {
    showToast('Analyze a scene before recording an audit entry.');
    return;
  }
  const payload = {
    pair_id: state.lastData.pair_id,
    reviewer: ($('revName').value || 'Analyst').trim(),
    model_verdict: state.lastData.overall_outcome,
    human_action: $('revAction').value,
    notes: $('revNotes').value || '',
    mode: state.lastData.mode || 'sample_replay',
    perturbation: state.lastData.perturbation || 'clean',
  };
  const resp = await fetch('/api/review', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    const err = await resp.json();
    showToast(err.detail || 'Could not save audit entry.');
    return;
  }
  $('revNotes').value = '';
  showToast('Immutable analyst audit entry saved.');
  await loadReviews();
}

async function init() {
  bindInteractiveStage();
  bindDropZone('dropT1', 'fileT1', 'prevT1', 'nameT1', 't1');
  bindDropZone('dropT2', 'fileT2', 'prevT2', 'nameT2', 't2');

  $('btnRandom').addEventListener('click', () => {
    document.querySelectorAll('.showcase-card').forEach((x) => x.classList.remove('active'));
    state.lastReq = { random_sample: true };
    runAnalyze();
  });

  $('btnToggleUpload').addEventListener('click', () => {
    $('uploadDrawer').classList.toggle('open');
  });

  $('btnRunUpload').addEventListener('click', () => {
    if (!state.uploadT1B64 || !state.uploadT2B64) {
      showToast('Please provide both T1 (Before) and T2 (After) images.');
      return;
    }
    document.querySelectorAll('.showcase-card').forEach((x) => x.classList.remove('active'));
    state.lastReq = {
      t1_b64: state.uploadT1B64,
      t2_b64: state.uploadT2B64,
      pair_id: `custom/${state.uploadT1Name || 't1'}_vs_${state.uploadT2Name || 't2'}`,
      caption: $('customCaption').value.trim() || undefined,
    };
    runAnalyze();
  });

  $('pertSelect').addEventListener('change', () => {
    if (state.lastReq.random_sample && state.lastData && state.lastData.source_file) {
      state.lastReq = { pair_file: state.lastData.source_file };
    }
    runAnalyze();
  });

  $('btnToggleGT').addEventListener('click', () => {
    const open = $('gtDrawer').classList.toggle('open');
    $('btnToggleGT').textContent = open ? 'Hide Ground Truth' : 'Reveal Ground Truth';
  });

  $('btnSubmitReview').addEventListener('click', submitReview);

  $('btnExport').addEventListener('click', () => {
    window.location.href = '/api/export';
  });

  const resp = await fetch('/api/meta');
  const meta = await resp.json();
  state.meta = meta;
  renderHardwareBadges(meta);
  renderShowcaseCards(meta.showcase || []);

  const sel = $('pertSelect');
  sel.innerHTML = '';
  (meta.perturbations || []).forEach((p) => {
    const opt = document.createElement('option');
    opt.value = p.id;
    opt.textContent = p.label;
    sel.appendChild(opt);
  });

  if (meta.showcase && meta.showcase.length) {
    state.lastReq = { pair_file: meta.showcase[0].file };
  }

  setWipe(50);
  setOverlayOpacity(72);
  await loadReviews();
  await runAnalyze();
}

document.addEventListener('DOMContentLoaded', init);
