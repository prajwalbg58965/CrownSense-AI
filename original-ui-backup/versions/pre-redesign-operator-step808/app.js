(() => {
  const MAX_POINTS = 60;
  const PALETTE = ['#58a6ff', '#3fb950', '#e3a82b', '#f778ba', '#a371f7', '#79c0ff'];

  const connDot = document.getElementById('connDot');
  const connText = document.getElementById('connText');
  const metricDevice = document.getElementById('metricDevice');
  const metricGpuStats = document.getElementById('metricGpuStats');
  const metricBackend = document.getElementById('metricBackend');
  const metricVideoFps = document.getElementById('metricVideoFps');
  const metricDetectFps = document.getElementById('metricDetectFps');
  const metricInfer = document.getElementById('metricInfer');
  const metricStages = document.getElementById('metricStages');
  const metricTotal = document.getElementById('metricTotal');
  const zoneLimitLabel = document.getElementById('zoneLimitLabel');
  const hottestBadge = document.getElementById('hottestBadge');
  const zonesEl = document.getElementById('zones');
  const alertsEl = document.getElementById('alerts');
  const pendingBadge = document.getElementById('pendingBadge');
  const streamImg = document.getElementById('stream');
  const streamCanvasBox = document.getElementById('streamCanvasBox');
  const replayVideo = document.getElementById('replayVideo');
  const replaySelect = document.getElementById('replaySelect');
  const feedHeading = document.getElementById('feedHeading');
  const streamPlaceholder = document.getElementById('streamPlaceholder');
  const pausedBadge = document.getElementById('pausedBadge');
  const videoPanel = document.getElementById('videoPanel');
  const videoPlayerShell = document.getElementById('videoPlayerShell');
  const playPauseBtn = document.getElementById('playPauseBtn');
  const replaySeekWrap = document.getElementById('replaySeekWrap');
  const replaySeek = document.getElementById('replaySeek');
  const replayTimeLabel = document.getElementById('replayTimeLabel');
  const fullscreenBtn = document.getElementById('fullscreenBtn');
  const soundToggle = document.getElementById('soundToggle');
  const overlayButtons = document.querySelectorAll('[data-overlay]');
  const editZonesBtn = document.getElementById('editZonesBtn');
  const zoneDrawSvg = document.getElementById('zoneDrawSvg');
  const zoneEditor = document.getElementById('zoneEditor');
  const drawPointCount = document.getElementById('drawPointCount');
  const newZoneName = document.getElementById('newZoneName');
  const newZoneLimit = document.getElementById('newZoneLimit');
  const undoPointBtn = document.getElementById('undoPointBtn');
  const clearPointsBtn = document.getElementById('clearPointsBtn');
  const saveZoneBtn = document.getElementById('saveZoneBtn');
  const zoneEditorMsg = document.getElementById('zoneEditorMsg');
  const zoneEditorList = document.getElementById('zoneEditorList');

  const overlays = { heatmap: true, boxes: true, zones: true, debug: false };
  let soundEnabled = false;
  let audioCtx = null;
  let highestSeenAlertId = null;
  let editingZones = false;
  let draftPoints = [];
  let savedZones = [];
  let activeReplay = null; // { name, data }
  let livePaused = false;
  let seekingReplay = false;

  function clearCharts() {
    [countChart, riskChart].forEach(c => {
      if (!c) return;
      c.data.labels = [];
      c.data.datasets = [];
      c.update('none');
    });
  }

  function formatDuration(sec) {
    const s = Math.max(0, Math.floor(sec));
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return `${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}`;
  }

  function findReplayFrameIdx(frames, timeS) {
    let lo = 0;
    let hi = frames.length - 1;
    let best = 0;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (frames[mid].time_s <= timeS) {
        best = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    return best;
  }

  function rebuildChartsFromFrames(framesSlice) {
    clearCharts();
    if (!framesSlice || framesSlice.length === 0) return;
    const zoneNames = Object.keys(framesSlice[0].zones || {});
    const labels = framesSlice.map(f => formatDuration(f.time_s));
    [
      [countChart, 'count'],
      [riskChart, 'score'],
    ].forEach(([chart, field]) => {
      if (!chart) return;
      chart.data.labels = labels.slice();
      chart.data.datasets = zoneNames.map((zn, idx) => {
        const color = PALETTE[idx % PALETTE.length];
        return {
          label: `Zone ${zn}`,
          data: framesSlice.map(f => Number((f.zones[zn] || {})[field]) || 0),
          borderColor: color,
          backgroundColor: color,
          tension: 0.25,
          pointRadius: 1.5,
          borderWidth: 2,
        };
      });
      chart.update('none');
    });
  }

  function syncReplayToTime(timeS) {
    if (!activeReplay || !activeReplay.data) return;
    const frames = activeReplay.data.frames || [];
    if (frames.length === 0) return;
    const idx = findReplayFrameIdx(frames, timeS);
    const frame = frames[idx];
    const zones = frame.zones || {};
    const total = Object.values(zones).reduce((sum, z) => sum + (Number(z.count) || 0), 0);

    metricBackend.textContent = activeReplay.data.backend || 'replay';
    metricDevice.textContent = 'REPLAY';
    metricGpuStats.textContent = 'MP4';
    metricVideoFps.textContent = Number(activeReplay.data.fps || 0).toFixed(1);
    metricDetectFps.textContent = Number(activeReplay.data.fps || 0).toFixed(1);
    metricInfer.textContent = 'offline';
    metricStages.textContent = `t=${formatDuration(frame.time_s)}`;
    metricTotal.textContent = formatCount(total);

    if (!seekingReplay && Number.isFinite(replayVideo.duration) && replayVideo.duration > 0) {
      replaySeek.max = String(replayVideo.duration);
      replaySeek.value = String(replayVideo.currentTime || 0);
      replayTimeLabel.textContent = `${formatDuration(replayVideo.currentTime)} / ${formatDuration(replayVideo.duration)}`;
    }

    renderZones(zones, activeReplay.data.zone_limit, frame.hottest_zone);
    const alerts = (activeReplay.data.alerts || [])
      .filter(a => a.time_s <= timeS)
      .map(a => ({ ...a, ts: a.time_s }));
    renderAlerts(alerts, true);
    rebuildChartsFromFrames(frames.slice(Math.max(0, idx - MAX_POINTS + 1), idx + 1));
  }

  async function refreshReplays() {
    try {
      const res = await fetch('/api/replays');
      if (!res.ok) return;
      const body = await res.json();
      const prev = replaySelect.value;
      const opts = ['<option value="">Live Feed</option>'].concat(
        (body.replays || []).map(r => {
          const dur = r.duration_s ? ` (${formatDuration(r.duration_s)})` : '';
          return `<option value="${escapeHtml(r.name)}">Replay: ${escapeHtml(r.name)}${dur}</option>`;
        })
      );
      replaySelect.innerHTML = opts.join('');
      if (prev && (body.replays || []).some(r => r.name === prev)) {
        replaySelect.value = prev;
      }
    } catch (_) {
      // Ignore transient errors.
    }
  }

  replaySelect.addEventListener('change', async () => {
    const name = replaySelect.value;
    if (!name) {
      activeReplay = null;
      replayVideo.pause();
      replayVideo.removeAttribute('src');
      replayVideo.hidden = true;
      replaySeekWrap.hidden = true;
      streamCanvasBox.hidden = false;
      pausedBadge.hidden = !livePaused;
      playPauseBtn.textContent = livePaused ? 'Play' : 'Pause';
      feedHeading.textContent = 'Live Surveillance Feed';
      overlayButtons.forEach(b => { b.disabled = false; });
      editZonesBtn.disabled = false;
      clearCharts();
      updateStreamUrl();
      tick();
      return;
    }

    const res = await fetch(`/api/replays/${encodeURIComponent(name)}/data`);
    if (!res.ok) return;
    const data = await res.json();
    activeReplay = { name, data };
    if (editingZones) editZonesBtn.click();
    overlayButtons.forEach(b => { b.disabled = true; });
    editZonesBtn.disabled = true;
    streamImg.removeAttribute('src');
    streamCanvasBox.hidden = true;
    streamPlaceholder.hidden = true;
    pausedBadge.hidden = true;
    replayVideo.hidden = false;
    replaySeekWrap.hidden = false;
    playPauseBtn.textContent = 'Play';
    feedHeading.textContent = `Replay: ${name}`;
    connDot.classList.remove('offline');
    connText.textContent = `Replay: ${name}`;
    replayVideo.src = `/api/replays/${encodeURIComponent(name)}/video`;
    syncReplayToTime(0);
  });

  replayVideo.addEventListener('timeupdate', () => syncReplayToTime(replayVideo.currentTime));
  replayVideo.addEventListener('seeked', () => syncReplayToTime(replayVideo.currentTime));
  replayVideo.addEventListener('loadedmetadata', () => {
    replaySeek.max = String(replayVideo.duration || 100);
    replaySeek.value = '0';
    replayTimeLabel.textContent = `00:00 / ${formatDuration(replayVideo.duration || 0)}`;
    syncReplayToTime(0);
  });
  replayVideo.addEventListener('play', () => {
    if (activeReplay) playPauseBtn.textContent = 'Pause';
  });
  replayVideo.addEventListener('pause', () => {
    if (activeReplay) playPauseBtn.textContent = 'Play';
  });

  replaySeek.addEventListener('input', () => {
    if (!activeReplay) return;
    seekingReplay = true;
    replayVideo.currentTime = Number(replaySeek.value) || 0;
  });
  replaySeek.addEventListener('change', () => {
    seekingReplay = false;
  });

  playPauseBtn.addEventListener('click', async () => {
    if (activeReplay) {
      if (replayVideo.paused) {
        await replayVideo.play();
      } else {
        replayVideo.pause();
      }
      return;
    }
    try {
      const res = await fetch('/api/stream/toggle', { method: 'POST' });
      if (res.ok) {
        const body = await res.json();
        livePaused = Boolean(body.paused);
        pausedBadge.hidden = !livePaused;
        playPauseBtn.textContent = livePaused ? 'Play' : 'Pause';
        tick();
      }
    } catch (_) {
      // Ignore transient toggle errors.
    }
  });

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function formatCount(n) {
    const num = Number(n) || 0;
    return Number.isInteger(num) ? String(num) : num.toFixed(1);
  }

  function playHighAlertChime() {
    if (!soundEnabled) return;
    const AudioContextCtor = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextCtor) return;
    try {
      if (!audioCtx) audioCtx = new AudioContextCtor();
      if (audioCtx.state === 'suspended') audioCtx.resume();
      const now = audioCtx.currentTime;
      [880, 660].forEach((freq, idx) => {
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(freq, now + idx * 0.14);
        gain.gain.setValueAtTime(0.08, now + idx * 0.14);
        gain.gain.exponentialRampToValueAtTime(0.001, now + idx * 0.14 + 0.12);
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start(now + idx * 0.14);
        osc.stop(now + idx * 0.14 + 0.13);
      });
    } catch (_) {
      // Ignore browser autoplay errors until user gesture.
    }
  }

  function buildLineChart(canvasId, ySuggestedMax) {
    if (!window.Chart) return null;
    const ctx = document.getElementById(canvasId).getContext('2d');
    return new Chart(ctx, {
      type: 'line',
      data: { labels: [], datasets: [] },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        scales: {
          x: {
            ticks: { color: '#93a1b3', maxTicksLimit: 7 },
            grid: { color: '#212936' }
          },
          y: {
            beginAtZero: true,
            suggestedMax: ySuggestedMax,
            ticks: { color: '#93a1b3' },
            grid: { color: '#212936' }
          }
        },
        plugins: {
          legend: { labels: { color: '#e6edf3', boxWidth: 12 } }
        }
      }
    });
  }

  const countChart = buildLineChart('countChart', undefined);
  const riskChart = buildLineChart('riskChart', 1.2);

  function pushChartSample(chart, zones, field) {
    if (!chart) return;
    const entries = Object.entries(zones);
    if (entries.length === 0) return;

    const label = new Date().toLocaleTimeString([], { hour12: false });
    chart.data.labels.push(label);
    if (chart.data.labels.length > MAX_POINTS) chart.data.labels.shift();

    entries.forEach(([zoneName, info], idx) => {
      let ds = chart.data.datasets.find(d => d.label === `Zone ${zoneName}`);
      if (!ds) {
        const color = PALETTE[idx % PALETTE.length];
        ds = {
          label: `Zone ${zoneName}`,
          data: new Array(chart.data.labels.length - 1).fill(null),
          borderColor: color,
          backgroundColor: color,
          tension: 0.25,
          pointRadius: 1.5,
          borderWidth: 2
        };
        chart.data.datasets.push(ds);
      }
      ds.data.push(Number(info[field]) || 0);
      if (ds.data.length > MAX_POINTS) ds.data.shift();
    });
    chart.update('none');
  }

  function updateStreamUrl() {
    const params = new URLSearchParams({
      heatmap: overlays.heatmap ? '1' : '0',
      boxes: overlays.boxes ? '1' : '0',
      zones: overlays.zones ? '1' : '0',
      debug: overlays.debug ? '1' : '0',
      v: String(Date.now())
    });
    streamImg.src = `/api/stream?${params.toString()}`;
    streamPlaceholder.hidden = true;
  }

  overlayButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      const key = btn.dataset.overlay;
      overlays[key] = !overlays[key];
      btn.classList.toggle('active', overlays[key]);
      btn.setAttribute('aria-pressed', String(overlays[key]));
      updateStreamUrl();
    });
  });

  fullscreenBtn.addEventListener('click', async () => {
    try {
      if (document.fullscreenElement === videoPlayerShell) {
        await document.exitFullscreen();
      } else if (videoPlayerShell.requestFullscreen) {
        await videoPlayerShell.requestFullscreen();
      }
    } catch (_) {
      // Fullscreen denied or unsupported.
    }
  });

  document.addEventListener('fullscreenchange', () => {
    const isFull = document.fullscreenElement === videoPlayerShell;
    fullscreenBtn.textContent = isFull ? 'Exit Fullscreen' : 'Fullscreen';
  });

  soundToggle.addEventListener('click', () => {
    soundEnabled = !soundEnabled;
    soundToggle.classList.toggle('active', soundEnabled);
    soundToggle.setAttribute('aria-pressed', String(soundEnabled));
    soundToggle.textContent = soundEnabled ? 'Sound: On' : 'Sound: Muted';
  });

  streamImg.addEventListener('error', () => {
    streamPlaceholder.hidden = false;
  });
  streamImg.addEventListener('load', () => {
    streamPlaceholder.hidden = true;
  });

  function renderDraftPolygon() {
    drawPointCount.textContent = `${draftPoints.length} point${draftPoints.length === 1 ? '' : 's'}`;
    const existingPolys = savedZones.map(z => {
      const pts = z.polygon.map(([x, y]) => `${(x * 100).toFixed(2)},${(y * 100).toFixed(2)}`).join(' ');
      return `<polygon points="${pts}" fill="rgba(88,166,255,0.08)" stroke="#58a6ff" stroke-width="0.4" stroke-dasharray="1.5,1"/>`;
    }).join('');
    const draftStr = draftPoints.map(([x, y]) => `${(x * 100).toFixed(2)},${(y * 100).toFixed(2)}`).join(' ');
    const draftShape = draftPoints.length >= 3
      ? `<polygon points="${draftStr}" fill="rgba(63,185,80,0.22)" stroke="#3fb950" stroke-width="0.6"/>`
      : draftPoints.length >= 2
        ? `<polyline points="${draftStr}" fill="none" stroke="#3fb950" stroke-width="0.6"/>`
        : '';
    const dots = draftPoints.map(([x, y]) =>
      `<circle cx="${(x * 100).toFixed(2)}" cy="${(y * 100).toFixed(2)}" r="1.2" fill="#3fb950"/>`
    ).join('');
    zoneDrawSvg.innerHTML = existingPolys + draftShape + dots;
  }

  function renderZoneEditorList() {
    if (savedZones.length === 0) {
      zoneEditorList.innerHTML = '<span class="muted">No zones defined.</span>';
      return;
    }
    zoneEditorList.innerHTML = savedZones.map(z => `
      <span class="zone-chip">
        <span>Zone ${escapeHtml(z.name)} (limit ${z.limit})</span>
        <button type="button" class="btn btn-dismiss" data-delete-zone="${escapeHtml(z.name)}">Delete</button>
      </span>
    `).join('');
  }

  async function refreshZoneList() {
    try {
      const res = await fetch('/api/zones');
      if (!res.ok) return;
      const data = await res.json();
      savedZones = data.zones || [];
      renderZoneEditorList();
      if (editingZones) renderDraftPolygon();
    } catch (_) {
      // Ignore transient errors.
    }
  }

  editZonesBtn.addEventListener('click', () => {
    editingZones = !editingZones;
    editZonesBtn.classList.toggle('active', editingZones);
    editZonesBtn.setAttribute('aria-pressed', String(editingZones));
    zoneDrawSvg.hidden = !editingZones;
    zoneEditor.hidden = !editingZones;
    zoneEditorMsg.textContent = '';
    if (editingZones) refreshZoneList();
  });

  zoneDrawSvg.addEventListener('click', event => {
    if (!editingZones) return;
    const rect = zoneDrawSvg.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
    draftPoints.push([Number(x.toFixed(4)), Number(y.toFixed(4))]);
    zoneEditorMsg.textContent = '';
    renderDraftPolygon();
  });

  undoPointBtn.addEventListener('click', () => {
    draftPoints.pop();
    renderDraftPolygon();
  });

  clearPointsBtn.addEventListener('click', () => {
    draftPoints = [];
    zoneEditorMsg.textContent = '';
    renderDraftPolygon();
  });

  saveZoneBtn.addEventListener('click', async () => {
    const name = newZoneName.value.trim();
    const limit = Number(newZoneLimit.value);
    zoneEditorMsg.classList.remove('ok');
    try {
      const res = await fetch('/api/zones', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name, polygon: draftPoints, limit })
      });
      const body = await res.json();
      if (!res.ok) {
        zoneEditorMsg.textContent = body.detail || 'Invalid zone.';
        return;
      }
      draftPoints = [];
      newZoneName.value = '';
      zoneEditorMsg.classList.add('ok');
      zoneEditorMsg.textContent = `Saved zone ${body.zone.name}.`;
      await refreshZoneList();
      tick();
    } catch (_) {
      zoneEditorMsg.textContent = 'Failed to save zone.';
    }
  });

  zoneEditorList.addEventListener('click', async event => {
    const btn = event.target.closest('button[data-delete-zone]');
    if (!btn) return;
    const name = btn.dataset.deleteZone;
    const res = await fetch(`/api/zones/${encodeURIComponent(name)}`, { method: 'DELETE' });
    if (res.ok) {
      zoneEditorMsg.classList.add('ok');
      zoneEditorMsg.textContent = `Deleted zone ${name}.`;
      await refreshZoneList();
      tick();
    }
  });

  function renderZones(zones, defaultLimit, hottestZone) {
    const fallbackLimit = Math.max(1, Number(defaultLimit) || 15);
    zoneLimitLabel.textContent = 'Per-zone limits';
    if (hottestZone) {
      hottestBadge.hidden = false;
      hottestBadge.textContent = `Hottest: Zone ${hottestZone}`;
    } else {
      hottestBadge.hidden = true;
    }
    const entries = Object.entries(zones);
    if (entries.length === 0) {
      zonesEl.innerHTML = '<div class="empty">Waiting for pipeline data...</div>';
      return;
    }

    zonesEl.innerHTML = entries.map(([name, v]) => {
      const cap = Math.max(1, Number(v.capacity || v.limit) || fallbackLimit);
      const risk = escapeHtml(v.risk || 'normal');
      const count = Number(v.count) || 0;
      const occPctRaw = v.occupancy_pct !== undefined ? Number(v.occupancy_pct) : (count / cap) * 100;
      const occPct = Math.max(0, occPctRaw).toFixed(1);
      const barPct = Math.min(100, Math.round(occPctRaw));
      const density1k = Number(v.density_per_1k || 0).toFixed(3);
      const densityPct = Math.min(100, Math.round(Number(v.density_norm || 0) * 100));
      const heatMean = Number(v.heat_intensity || 0).toFixed(2);
      const flowSpeed = Number(v.flow_speed || 0).toFixed(2);
      const inCount = Number(v.in_count || 0);
      const outCount = Number(v.out_count || 0);
      const hotTag = hottestZone === name ? '<span class="hottest-badge">HOT</span>' : '';
      const reason = escapeHtml(v.reason || v.cause || 'normal occupancy');
      return `
        <div class="zone-card ${risk}">
          <div class="zone-head">
            <span class="zone-name">Zone ${escapeHtml(name)} ${hotTag}</span>
            <span class="risk-badge ${risk}">${risk}</span>
          </div>
          <div class="zone-count-row">
            <span class="zone-count">${formatCount(count)} <span class="muted">/ ${cap}</span></span>
            <span class="zone-score">${occPct}% occ</span>
          </div>
          <div class="limit-track" role="progressbar" aria-valuenow="${barPct}" aria-valuemin="0" aria-valuemax="100">
            <div class="limit-fill ${risk}" style="width: ${barPct}%"></div>
          </div>
          <div class="zone-density-row">
            <span>Density: ${density1k}/1k px</span>
            <span>Heat: ${heatMean}</span>
          </div>
          <div class="density-track" role="progressbar" aria-valuenow="${densityPct}" aria-valuemin="0" aria-valuemax="100">
            <div class="density-fill" style="width: ${densityPct}%"></div>
          </div>
          <div class="zone-density-row">
            <span>Speed: ${flowSpeed} px/s</span>
            <span>In: ${inCount} / Out: ${outCount}</span>
          </div>
          <div class="zone-cause">Reason: ${reason}</div>
        </div>
      `;
    }).join('');
  }

  function sortAlerts(alerts) {
    return alerts.slice().sort((a, b) => {
      const ap = a.status === 'pending' ? 0 : 1;
      const bp = b.status === 'pending' ? 0 : 1;
      if (ap !== bp) return ap - bp;
      return (b.id || 0) - (a.id || 0) || (b.ts || 0) - (a.ts || 0);
    });
  }

  function renderAlerts(alerts, isReplayTime = false) {
    const pendingCount = alerts.filter(a => a.status === 'pending').length;
    pendingBadge.textContent = `${pendingCount} pending`;

    if (alerts.length === 0) {
      alertsEl.innerHTML = '<div class="empty">No alerts yet.</div>';
      return;
    }

    const ordered = sortAlerts(alerts);
    alertsEl.innerHTML = ordered.map(a => {
      const risk = escapeHtml(a.risk || 'medium');
      const status = escapeHtml(a.status || 'pending');
      const resolvedClass = a.status !== 'pending' ? 'resolved' : '';
      const ts = isReplayTime
        ? formatDuration(Number(a.time_s ?? a.ts) || 0)
        : new Date((a.ts || 0) * 1000).toLocaleTimeString([], { hour12: false });
      const confirmDisabled = (isReplayTime || a.status === 'confirmed') ? 'disabled' : '';
      const dismissDisabled = (isReplayTime || a.status === 'dismissed') ? 'disabled' : '';
      const thumbHtml = (!isReplayTime && a.has_frame)
        ? `<img class="alert-thumb" src="/api/alerts/${a.id}/frame" alt="Snapshot for alert ${a.id}" loading="lazy">`
        : '';
      const countMeta = a.count !== null && a.count !== undefined && a.limit
        ? ` &bull; ${formatCount(a.count)}/${a.limit}`
        : '';
      return `
        <div class="alert-item ${risk} ${resolvedClass}">
          <div class="alert-top">
            <div class="alert-tags">
              <span class="risk-badge ${risk}">${risk}</span>
              <span>Zone ${escapeHtml(a.zone)}</span>
              <span>&bull; ${escapeHtml(a.kind)}${countMeta}</span>
            </div>
            <div class="alert-tags">
              <span class="status-badge ${status}">${status}</span>
              <span class="alert-time">${ts}</span>
            </div>
          </div>
          <div class="alert-msg">${escapeHtml(a.message)}</div>
          ${thumbHtml}
          <div class="alert-actions">
            <button type="button" class="btn btn-confirm" data-alert-id="${a.id}" data-action="confirmed" ${confirmDisabled}>
              Confirm
            </button>
            <button type="button" class="btn btn-dismiss" data-alert-id="${a.id}" data-action="dismissed" ${dismissDisabled}>
              Dismiss
            </button>
          </div>
        </div>
      `;
    }).join('');
  }

  alertsEl.addEventListener('click', async event => {
    const btn = event.target.closest('button[data-alert-id]');
    if (!btn) return;
    const id = btn.dataset.alertId;
    const status = btn.dataset.action;
    await fetch(`/api/alerts/${id}/${status}`, { method: 'POST' });
    tick();
  });

  function checkHighAlertSound(alerts) {
    const maxId = alerts.reduce((mx, a) => Math.max(mx, Number(a.id) || 0), 0);
    if (highestSeenAlertId === null) {
      highestSeenAlertId = maxId;
      return;
    }
    const hasNewHigh = alerts.some(
      a =>
        (Number(a.id) || 0) > highestSeenAlertId &&
        (a.risk === 'high' || a.risk === 'critical') &&
        a.status === 'pending'
    );
    highestSeenAlertId = Math.max(highestSeenAlertId, maxId);
    if (hasNewHigh) playHighAlertChime();
  }

  async function tick() {
    if (activeReplay) return;
    try {
      const res = await fetch('/api/state');
      if (!res.ok) throw new Error(res.statusText);
      const s = await res.json();

      if (s.stream_status === 'disconnected') {
        connDot.classList.add('offline');
        connText.textContent = 'Camera disconnected';
      } else if (s.stream_status === 'ended') {
        connDot.classList.add('offline');
        connText.textContent = 'Video ended';
      } else if (s.paused || s.stream_status === 'paused') {
        connDot.classList.remove('offline');
        connText.textContent = 'Paused';
      } else {
        connDot.classList.remove('offline');
        connText.textContent = 'Live';
      }

      livePaused = Boolean(s.paused);
      pausedBadge.hidden = !livePaused;
      playPauseBtn.textContent = livePaused ? 'Play' : 'Pause';

      const gpu = s.gpu || {};
      if (gpu.using_gpu) {
        const shortName = String(gpu.device_name || 'GPU')
          .replace(/NVIDIA GeForce /i, '')
          .replace(/ Laptop GPU/i, '');
        metricDevice.textContent = `CUDA (${shortName})`;
        const utilTxt = gpu.gpu_util_pct !== null && gpu.gpu_util_pct !== undefined
          ? `${Math.round(gpu.gpu_util_pct)}%`
          : '--';
        const vramTxt = gpu.vram_used_mb !== null && gpu.vram_total_mb !== null
          ? `${Math.round(gpu.vram_used_mb)}/${Math.round(gpu.vram_total_mb)} MB`
          : '--';
        metricGpuStats.textContent = `${utilTxt} · ${vramTxt}`;
      } else {
        metricDevice.textContent = 'CPU';
        metricGpuStats.textContent = gpu.cuda_available ? 'CUDA idle' : 'No GPU';
      }

      const zones = s.zones || {};
      const alerts = s.alerts || [];
      const total = Object.values(zones).reduce((sum, z) => sum + (Number(z.count) || 0), 0);

      const vfps = s.video_fps !== undefined ? s.video_fps : (s.fps || 0);
      const dfps = s.detection_fps || 0;
      metricBackend.textContent = s.backend || '--';
      metricVideoFps.textContent = Number(vfps).toFixed(1);
      metricDetectFps.textContent = Number(dfps).toFixed(1);
      metricInfer.textContent = `${Number(s.inference_ms || 0).toFixed(1)} ms`;
      const st = s.stage_ms || {};
      if (Object.keys(st).length > 0) {
        metricStages.textContent = `D ${st.detect ?? 0} | F ${st.flow ?? 0} | H ${st.heatmap ?? 0} | Dr ${st.draw ?? 0} | E ${st.encode ?? 0} ms`;
      }
      metricTotal.textContent = formatCount(total);

      renderZones(zones, s.zone_limit, s.hottest_zone);
      renderAlerts(alerts);
      checkHighAlertSound(alerts);
      pushChartSample(countChart, zones, 'count');
      pushChartSample(riskChart, zones, 'score');
    } catch (_) {
      connDot.classList.add('offline');
      connText.textContent = 'Reconnecting...';
    }
  }

  refreshReplays();
  setInterval(tick, 1000);
  setInterval(refreshReplays, 10000);
  tick();
})();
