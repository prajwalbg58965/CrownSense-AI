(() => {
  const PAGE_TITLES = {
    live: 'Live Monitoring',
    overview: 'Operations Overview',
    zones: 'Zone Management',
    incidents: 'Incident Centre',
    analytics: 'Analytics',
    settings: 'Settings',
  };
  const SEV_ORDER = { normal: 0, moderate: 1, high: 2, critical: 3 };
  const PALETTE = ['#22D3EE', '#2DD4BF', '#FBBF24', '#F97316', '#38BDF8', '#A78BFA'];

  // Navigation & Global Chrome
  const appSidebar = document.getElementById('appSidebar');
  const sidebarToggleBtn = document.getElementById('sidebarToggleBtn');
  const navLinks = document.querySelectorAll('.nav-link[data-view]');
  const views = document.querySelectorAll('.view');
  const jumpButtons = document.querySelectorAll('[data-jump]');
  const navIncBadge = document.getElementById('navIncBadge');
  const pageTitle = document.getElementById('pageTitle');
  const topbarCamPill = document.getElementById('topbarCamPill');
  const topModeBadge = document.getElementById('topModeBadge');
  const topSysDot = document.getElementById('topSysDot');
  const topSysText = document.getElementById('topSysText');
  const topFps = document.getElementById('topFps');
  const topInfer = document.getElementById('topInfer');
  const topVram = document.getElementById('topVram');
  const sideMonDot = document.getElementById('sideMonDot');
  const sideMonText = document.getElementById('sideMonText');
  const sideConnDot = document.getElementById('sideConnDot');
  const sideConnText = document.getElementById('sideConnText');
  const sideCamDot = document.getElementById('sideCamDot');
  const sideCamText = document.getElementById('sideCamText');
  const sideGpuDot = document.getElementById('sideGpuDot');
  const sideGpuText = document.getElementById('sideGpuText');
  const sideCalDot = document.getElementById('sideCalDot');
  const sideHealthText = document.getElementById('sideHealthText');
  const sideCalText = document.getElementById('sideCalText');
  const soundToggle = document.getElementById('soundToggle');

  // Operations Overview
  const ovHeroBanner = document.getElementById('ovHeroBanner');
  const ovHeadline = document.getElementById('ovHeadline');
  const ovSubline = document.getElementById('ovSubline');
  const ovCalStatusBadge = document.getElementById('ovCalStatusBadge');
  const ovTotalPeople = document.getElementById('ovTotalPeople');
  const ovActiveCams = document.getElementById('ovActiveCams');
  const ovActiveCamName = document.getElementById('ovActiveCamName');
  const ovAttnZones = document.getElementById('ovAttnZones');
  const ovTotalZonesMeta = document.getElementById('ovTotalZonesMeta');
  const ovCritCount = document.getElementById('ovCritCount');
  const ovTotalActiveInc = document.getElementById('ovTotalActiveInc');
  const ovSysHealthVal = document.getElementById('ovSysHealthVal');
  const ovSysHealthMeta = document.getElementById('ovSysHealthMeta');
  const ovZoneMapSvg = document.getElementById('ovZoneMapSvg');
  const ovZoneSummaryList = document.getElementById('ovZoneSummaryList');
  const ovTimeline = document.getElementById('ovTimeline');
  const ovHealthDev = document.getElementById('ovHealthDev');
  const ovHealthGpu = document.getElementById('ovHealthGpu');
  const ovHealthFps = document.getElementById('ovHealthFps');
  const ovHealthStage = document.getElementById('ovHealthStage');
  const ovHealthDet = document.getElementById('ovHealthDet');

  // Live Monitoring
  const livePlayerShell = document.getElementById('livePlayerShell');
  const liveDot = document.getElementById('liveDot');
  const liveCamTitle = document.getElementById('liveCamTitle');
  const liveStreamBadge = document.getElementById('liveStreamBadge');
  const hudResLabel = document.getElementById('hudResLabel');
  const hudFpsLabel = document.getElementById('hudFpsLabel');
  const liveSourceStatusTxt = document.getElementById('liveSourceStatusTxt');
  const liveSourceSelect = document.getElementById('liveSourceSelect');
  const replaySelect = document.getElementById('replaySelect');
  const liveVideoUpload = document.getElementById('liveVideoUpload');
  const liveUploadStatus = document.getElementById('liveUploadStatus');
  const streamCanvasBox = document.getElementById('streamCanvasBox');
  const streamImg = document.getElementById('stream');
  const replayVideo = document.getElementById('replayVideo');
  const pausedBadge = document.getElementById('pausedBadge');
  const streamLoadingOverlay = document.getElementById('streamLoadingOverlay');
  const streamLoadingText = document.getElementById('streamLoadingText');
  const streamErrorBanner = document.getElementById('streamErrorBanner');
  const streamPlaceholder = document.getElementById('streamPlaceholder');
  const playPauseBtn = document.getElementById('playPauseBtn');
  const replaySeekWrap = document.getElementById('replaySeekWrap');
  const replaySeek = document.getElementById('replaySeek');
  const replayTimeLabel = document.getElementById('replayTimeLabel');
  const fullscreenBtn = document.getElementById('fullscreenBtn');
  const overlayButtons = document.querySelectorAll('[data-overlay]');
  const liveTotalPeople = document.getElementById('liveTotalPeople');
  const liveTrackedSub = document.getElementById('liveTrackedSub');
  const liveMaxSeverity = document.getElementById('liveMaxSeverity');
  const liveAttZonesSub = document.getElementById('liveAttZonesSub');
  const camStatFps = document.getElementById('camStatFps');
  const camStatInfer = document.getElementById('camStatInfer');
  const liveGpuTile = document.getElementById('liveGpuTile');
  const liveVramTile = document.getElementById('liveVramTile');
  const liveZoneCards = document.getElementById('liveZoneCards');
  const camStatDevice = document.getElementById('camStatDevice');
  const liveConfStats = document.getElementById('liveConfStats');
  const liveRawFilt = document.getElementById('liveRawFilt');
  const camStatStages = document.getElementById('camStatStages');
  const camStatCal = document.getElementById('camStatCal');
  const liveIdsCount = document.getElementById('liveIdsCount');
  const liveActiveIdsWrap = document.getElementById('liveActiveIdsWrap');
  const diagPanel = document.getElementById('diagPanel');
  const diagSahiBadge = document.getElementById('diagSahiBadge');
  const diagInfRes = document.getElementById('diagInfRes');
  const diagRawFiltered = document.getElementById('diagRawFiltered');
  const diagMeanConf = document.getElementById('diagMeanConf');
  const diagLostTracks = document.getElementById('diagLostTracks');
  const diagDetectMs = document.getElementById('diagDetectMs');
  const diagActiveIds = document.getElementById('diagActiveIds');
  const camStatSource = document.getElementById('camStatSource');

  // Zone Management & Calibration
  const modeZoneBtn = document.getElementById('modeZoneBtn');
  const modeCalBtn = document.getElementById('modeCalBtn');
  const zoneCanvasInstruction = document.getElementById('zoneCanvasInstruction');
  const zoneStreamImg = document.getElementById('zoneStreamImg');
  const zoneDrawSvg = document.getElementById('zoneDrawSvg');
  const drawPointCount = document.getElementById('drawPointCount');
  const undoPointBtn = document.getElementById('undoPointBtn');
  const clearPointsBtn = document.getElementById('clearPointsBtn');
  const zoneEditorPanel = document.getElementById('zoneEditorPanel');
  const zoneFormHeading = document.getElementById('zoneFormHeading');
  const newZoneResetBtn = document.getElementById('newZoneResetBtn');
  const zoneForm = document.getElementById('zoneForm');
  const zoneNameInput = document.getElementById('zoneNameInput');
  const zoneAreaInput = document.getElementById('zoneAreaInput');
  const zoneLimitInput = document.getElementById('zoneLimitInput');
  const deleteZoneBtn = document.getElementById('deleteZoneBtn');
  const zoneFormMsg = document.getElementById('zoneFormMsg');
  const calibrationPanel = document.getElementById('calibrationPanel');
  const calBadge = document.getElementById('calBadge');
  const calibrationForm = document.getElementById('calibrationForm');
  const calModeSelect = document.getElementById('calModeSelect');
  const calHomogFields = document.getElementById('calHomogFields');
  const calWidthM = document.getElementById('calWidthM');
  const calHeightM = document.getElementById('calHeightM');
  const calScaleFields = document.getElementById('calScaleFields');
  const calRefDistM = document.getElementById('calRefDistM');
  const calFormMsg = document.getElementById('calFormMsg');
  const zoneTableBody = document.getElementById('zoneTableBody');

  // Incident Centre
  const incActiveCount = document.getElementById('incActiveCount');
  const incCritCount = document.getElementById('incCritCount');
  const incHighCount = document.getElementById('incHighCount');
  const incModCount = document.getElementById('incModCount');
  const incResCount = document.getElementById('incResCount');
  const incSummaryLine = document.getElementById('incSummaryLine');
  const incStatusFilter = document.getElementById('incStatusFilter');
  const incSevFilter = document.getElementById('incSevFilter');
  const incidentTableBody = document.getElementById('incidentTableBody');
  const incidentEvidence = document.getElementById('incidentEvidence');

  // Analytics
  const anRangeGroup = document.getElementById('anRangeGroup');
  const anSummaryBody = document.getElementById('anSummaryBody');

  // Settings
  const setCameraSelect = document.getElementById('setCameraSelect');
  const setSwitchCamBtn = document.getElementById('setSwitchCamBtn');
  const setVideoUpload = document.getElementById('setVideoUpload');
  const setSourceMsg = document.getElementById('setSourceMsg');
  const setDevHealth = document.getElementById('setDevHealth');
  const setGpuHealth = document.getElementById('setGpuHealth');
  const setFpsHealth = document.getElementById('setFpsHealth');
  const setCalHealth = document.getElementById('setCalHealth');
  const settingsForm = document.getElementById('settingsForm');
  const setFormMsg = document.getElementById('setFormMsg');

  // Runtime state (Live Monitoring opens first!)
  let currentView = 'live';
  const overlays = {
    boxes: true,
    ids: true,
    conf: false,
    zones: true,
    heatmap: true,
    flow: true,
    debug: false,
  };
  let livePaused = false;
  let activeReplay = null;
  let seekingReplay = false;
  let soundEnabled = false;
  let audioCtx = null;
  let highestSeenAlertId = null;

  let latestState = null;
  let savedZones = [];
  let zoneToolMode = 'zone';
  let editingZoneName = null;
  let draftPoints = [];
  let calDraftPoints = [];
  let selectedIncidentId = null;
  let analyticsWindowSec = 300;
  let switchToken = 0;
  let switchInFlight = false;
  const liveHistory = [];

  function esc(v) {
    return String(v ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function fmtNum(n) {
    const x = Number(n) || 0;
    return Number.isInteger(x) ? String(x) : x.toFixed(1);
  }

  function fmtDur(sec) {
    const s = Math.max(0, Math.floor(sec));
    return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
  }

  function fmtTime(ts) {
    if (!ts) return '--:--:--';
    return new Date(ts * 1000).toLocaleTimeString([], { hour12: false });
  }

  function isActiveStatus(s) {
    return s === 'pending' || s === 'acknowledged';
  }

  function sevPill(r) {
    const key = String(r || 'normal').toLowerCase();
    return `<span class="sev-pill ${esc(key)}">${esc(key)}</span>`;
  }

  function densityLabel(z) {
    if (z.density_sqm !== null && z.density_sqm !== undefined) {
      return `${Number(z.density_sqm).toFixed(2)} p/m²`;
    }
    if (z.relative_concentration !== undefined) {
      return `${Math.round(Number(z.relative_concentration) * 100)}% rel.`;
    }
    return `${Number(z.density_value || 0).toFixed(1)} ${z.density_unit || ''}`;
  }

  // Collapsible Sidebar
  if (sidebarToggleBtn && appSidebar) {
    sidebarToggleBtn.addEventListener('click', () => {
      const collapsed = appSidebar.classList.toggle('collapsed');
      sidebarToggleBtn.setAttribute('aria-expanded', String(!collapsed));
      sidebarToggleBtn.title = collapsed ? 'Expand sidebar' : 'Collapse sidebar';
    });
  }

  // Stream management
  function streamUrl(custom = null) {
    const c = custom || overlays;
    const p = new URLSearchParams({
      heatmap: c.heatmap ? '1' : '0',
      boxes: c.boxes ? '1' : '0',
      ids: c.ids ? '1' : '0',
      conf: c.conf ? '1' : '0',
      zones: c.zones ? '1' : '0',
      flow: c.flow ? '1' : '0',
      debug: c.debug ? '1' : '0',
      v: String(Date.now()),
    });
    return `/api/stream?${p.toString()}`;
  }

  function setStreamLoading(active, text = 'Switching video source...') {
    if (!streamLoadingOverlay) return;
    streamLoadingOverlay.hidden = !active;
    if (active && streamLoadingText) streamLoadingText.textContent = text;
  }

  function setStreamError(message = '') {
    if (!streamErrorBanner) return;
    streamErrorBanner.hidden = !message;
    streamErrorBanner.textContent = message || '';
  }

  function reconnectLiveStream(reason = 'sync') {
    if (!streamImg || currentView !== 'live' || activeReplay) return;
    const url = streamUrl();
    console.info('[CrowdSense] Updating MJPEG stream URL:', url, `(${reason})`);
    streamPlaceholder.hidden = true;
    streamImg.src = '';
    streamImg.src = url;
  }

  function syncActiveStreams() {
    if (zoneStreamImg) zoneStreamImg.removeAttribute('src');
    if (currentView === 'live' && !activeReplay) {
      reconnectLiveStream('view-active');
    } else {
      if (streamImg) streamImg.src = '';
      if (currentView === 'zones' && zoneStreamImg) {
        zoneStreamImg.src = streamUrl({ heatmap: false, boxes: true, ids: true, conf: false, zones: true, flow: false, debug: false });
      }
    }
  }

  function setView(name) {
    currentView = name;
    pageTitle.textContent = PAGE_TITLES[name] || 'CrowdSense';
    navLinks.forEach(btn => {
      const match = btn.dataset.view === name;
      btn.classList.toggle('active', match);
      if (match) btn.setAttribute('aria-current', 'page');
      else btn.removeAttribute('aria-current');
    });
    views.forEach(v => { v.hidden = v.id !== `view-${name}`; });
    syncActiveStreams();
    if (latestState) {
      if (name === 'live' && !activeReplay) renderLive(latestState, false);
      if (name === 'overview') renderOverview(latestState);
      if (name === 'zones') { renderZoneTable(); renderZoneTrendChart(); }
      if (name === 'incidents') renderIncidentCentre();
    }
    if (name === 'zones') { refreshZones(); loadCalibration(); }
    if (name === 'analytics') refreshAnalytics();
    if (name === 'settings') { refreshCameras(); loadSettings(); }
  }

  navLinks.forEach(b => b.addEventListener('click', () => setView(b.dataset.view)));
  jumpButtons.forEach(b => b.addEventListener('click', () => setView(b.dataset.jump)));

  // Dark Surveillance Charts
  const AXIS_COLOR = '#94A3B8';
  const GRID_COLOR = '#1E293B';

  function createLineChart(canvasId, yMax = undefined) {
    if (!window.Chart || !document.getElementById(canvasId)) return null;
    const ctx = document.getElementById(canvasId).getContext('2d');
    return new Chart(ctx, {
      type: 'line',
      data: { labels: [], datasets: [] },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        scales: {
          x: { ticks: { color: AXIS_COLOR, maxTicksLimit: 8, font: { size: 10.5 } }, grid: { color: GRID_COLOR } },
          y: { beginAtZero: true, suggestedMax: yMax, ticks: { color: AXIS_COLOR, font: { size: 10.5 } }, grid: { color: GRID_COLOR } },
        },
        plugins: {
          legend: { labels: { color: '#F1F5F9', boxWidth: 11, font: { size: 11 } } },
        },
      },
    });
  }

  function createBarChart(canvasId, stacked = false) {
    if (!window.Chart || !document.getElementById(canvasId)) return null;
    const ctx = document.getElementById(canvasId).getContext('2d');
    return new Chart(ctx, {
      type: 'bar',
      data: { labels: [], datasets: [] },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        scales: {
          x: { stacked, ticks: { color: AXIS_COLOR, font: { size: 11 } }, grid: { display: false } },
          y: { stacked, beginAtZero: true, ticks: { color: AXIS_COLOR, font: { size: 10.5 } }, grid: { color: GRID_COLOR } },
        },
        plugins: { legend: { labels: { color: '#F1F5F9', boxWidth: 11, font: { size: 11 } } } },
      },
    });
  }

  const ovTrendChart = createLineChart('ovTrendChart');
  const ovSevChart = window.Chart && document.getElementById('ovSevChart')
    ? new Chart(document.getElementById('ovSevChart').getContext('2d'), {
        type: 'doughnut',
        data: { labels: ['Normal', 'Moderate', 'High', 'Critical'], datasets: [{ data: [0, 0, 0, 0], backgroundColor: ['#22C55E', '#FBBF24', '#F97316', '#EF4444'], borderColor: '#111C2E', borderWidth: 2 }] },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: false,
          cutout: '62%',
          plugins: { legend: { position: 'right', labels: { color: '#F1F5F9', boxWidth: 10, font: { size: 11 } } } },
        },
      })
    : null;
  const ovCompChart = createBarChart('ovCompChart', false);
  const zoneTrendChart = createLineChart('zoneTrendChart');
  const anPopChart = createLineChart('anPopChart');
  const anDensChart = createLineChart('anDensChart');
  const anZoneCompChart = createBarChart('anZoneCompChart', false);
  const anSpeedIncChart = createLineChart('anSpeedIncChart');
  const anIncHistChart = createBarChart('anIncHistChart', true);

  // 1. LIVE MONITORING RENDER
  function renderLive(s, isReplay = false) {
    const zones = s.zones || {};
    const cal = s.calibration || {};
    const dg = s.diagnostics || {};
    const gpu = s.gpu || {};
    const entries = Object.entries(zones);

    const totalPop = entries.reduce((sum, [, z]) => sum + (Number(z.count) || 0), 0);
    const attnCount = entries.filter(([, z]) => (SEV_ORDER[z.risk] || 0) >= 1).length;
    let worst = 'normal';
    entries.forEach(([, z]) => {
      if ((SEV_ORDER[z.risk] || 0) > (SEV_ORDER[worst] || 0)) worst = z.risk;
    });

    liveCamTitle.textContent = s.camera_source || 'Camera 01';
    liveStreamBadge.textContent = isReplay ? 'REPLAY' : (s.paused ? 'PAUSED' : String(s.stream_status || 'LIVE').toUpperCase());
    liveDot.className = 'status-dot ' + (s.stream_status === 'disconnected' || s.stream_status === 'ended' ? 'dot-err' : (s.paused ? 'dot-warn' : ''));
    hudResLabel.textContent = String(dg.inference_res || '1280px');
    hudFpsLabel.textContent = `${Number(s.video_fps || 0).toFixed(1)} FPS`;
    liveSourceStatusTxt.textContent = `Active: ${s.camera_source || '--'}`;

    const ids = Array.isArray(dg.active_track_ids) ? dg.active_track_ids : [];
    liveTotalPeople.textContent = fmtNum(totalPop);
    liveTrackedSub.textContent = `${dg.confirmed_count ?? ids.length} confirmed tracks`;
    liveMaxSeverity.innerHTML = sevPill(worst);
    liveAttZonesSub.textContent = `${attnCount} of ${entries.length} zones elevated`;

    camStatFps.textContent = `${Number(s.video_fps || 0).toFixed(1)} / ${Number(s.detection_fps || 0).toFixed(1)}`;
    camStatInfer.textContent = `${Number(s.inference_ms || 0).toFixed(1)} ms infer`;
    liveGpuTile.textContent = gpu.using_gpu ? `${Math.round(gpu.gpu_util_pct || 0)}% util` : 'CPU';
    liveVramTile.textContent = gpu.using_gpu && gpu.vram_used_mb
      ? `${Math.round(gpu.vram_used_mb)} / ${Math.round(gpu.vram_total_mb)} MB`
      : 'No CUDA';

    camStatDevice.textContent = gpu.using_gpu ? `CUDA (${gpu.device_name})` : 'CPU';
    const meanC = Number(dg.mean_raw_conf || 0).toFixed(2);
    const minC = Number(dg.min_raw_conf || 0).toFixed(2);
    const maxC = Number(dg.max_raw_conf || 0).toFixed(2);
    liveConfStats.textContent = (dg.raw_count || 0) > 0 ? `${meanC} (${minC}–${maxC})` : '--';
    liveRawFilt.textContent = `${dg.raw_count ?? 0} / ${dg.filtered_count ?? 0} / ${dg.lost_track_count ?? 0}`;
    const st = s.stage_ms || {};
    camStatStages.textContent = `Det ${st.detect ?? 0} · Flow ${st.flow ?? 0} · Heat ${st.heatmap ?? 0} ms`;
    camStatCal.textContent = cal.is_calibrated ? `${cal.mode} (Physical m²)` : 'Uncalibrated (Relative)';

    liveIdsCount.textContent = String(ids.length);
    liveActiveIdsWrap.innerHTML = ids.length === 0
      ? '<span class="muted-sm">No active tracks</span>'
      : ids.slice(0, 60).map(id => `<span class="id-chip">#${id}</span>`).join('') + (ids.length > 60 ? `<span class="id-chip">+${ids.length - 60}</span>` : '');

    diagSahiBadge.textContent = dg.sahi_active
      ? `SAHI ${dg.tile_count || ''}T`
      : String(dg.tiling_mode || 'auto').toUpperCase();

    if (diagPanel) {
      diagPanel.hidden = !overlays.debug;
      if (overlays.debug) {
        diagInfRes.textContent = String(dg.inference_res || '--');
        diagRawFiltered.textContent = `${dg.raw_count ?? 0} / ${dg.filtered_count ?? 0}`;
        diagMeanConf.textContent = meanC;
        diagLostTracks.textContent = String(dg.lost_track_count ?? 0);
        diagDetectMs.textContent = `${Number(dg.detect_ms ?? s.inference_ms ?? 0).toFixed(1)} ms`;
        const idPreview = ids.length ? `${ids.slice(0, 8).join(', ')}${ids.length > 8 ? ` (+${ids.length - 8})` : ''}` : 'none';
        diagActiveIds.textContent = `${ids.length}: [${idPreview}]`;
        camStatSource.textContent = s.camera_source || '--';
      }
    }

    liveZoneCards.innerHTML = entries.length === 0
      ? '<div class="empty-state">Waiting for zone telemetry...</div>'
      : entries.map(([name, z]) => {
          const pct = Math.max(0, Math.min(100, Math.round(Number(z.occupancy_pct || 0))));
          return `
            <div class="zone-mini ${esc(z.risk || 'normal')}">
              <div class="zm-top">
                <strong>Zone ${esc(name)}</strong>
                ${sevPill(z.risk)}
              </div>
              <div class="zm-mid">
                <span class="mono"><strong>${fmtNum(z.count)}</strong> people</span>
                <span class="mono">${esc(densityLabel(z))}</span>
              </div>
              <div class="zm-bar-track"><div class="zm-bar-fill" style="width:${pct}%"></div></div>
              <div class="muted-sm">${esc(z.reason)} · ${Number(z.flow_speed || 0).toFixed(1)} ${esc(z.speed_unit || 'px/s')} · In ${z.in_count ?? 0}/Out ${z.out_count ?? 0}</div>
            </div>
          `;
        }).join('');
  }

  overlayButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      const k = btn.dataset.overlay;
      overlays[k] = !overlays[k];
      btn.classList.toggle('active', overlays[k]);
      btn.setAttribute('aria-pressed', String(overlays[k]));
      if (diagPanel && k === 'debug') diagPanel.hidden = !overlays.debug;
      syncActiveStreams();
    });
  });

  // 2. OPERATIONS OVERVIEW RENDER
  function renderOverview(s) {
    const zones = s.zones || {};
    const entries = Object.entries(zones);
    const alerts = s.alerts || [];
    const activeAlerts = alerts.filter(a => isActiveStatus(a.status));
    const critAlerts = activeAlerts.filter(a => a.risk === 'critical');
    const attnZones = entries.filter(([, z]) => (SEV_ORDER[z.risk] || 0) >= 1);
    const totalPop = entries.reduce((sum, [, z]) => sum + (Number(z.count) || 0), 0);

    let worst = 'normal';
    entries.forEach(([, z]) => {
      if ((SEV_ORDER[z.risk] || 0) > (SEV_ORDER[worst] || 0)) worst = z.risk;
    });

    ovHeroBanner.className = `status-banner sev-${worst}`;
    const headlines = {
      normal: 'All Monitored Zones Operating Within Safe Density',
      moderate: 'Moderate Crowd Accumulation Detected',
      high: 'High Crowd Density — Supervisor Attention Advised',
      critical: 'Critical Crowd Conditions — Immediate Intervention Needed',
    };
    ovHeadline.textContent = headlines[worst] || headlines.normal;
    ovSubline.textContent = `${fmtNum(totalPop)} people tracked across ${entries.length} zones · ${activeAlerts.length} active incident${activeAlerts.length === 1 ? '' : 's'}`;

    const cal = s.calibration || {};
    ovCalStatusBadge.textContent = cal.is_calibrated ? `Calibrated: ${cal.mode}` : 'Relative Density Mode';
    ovCalStatusBadge.classList.toggle('calibrated', Boolean(cal.is_calibrated));

    ovTotalPeople.textContent = fmtNum(totalPop);
    ovActiveCams.textContent = s.stream_status === 'disconnected' ? '0' : '1';
    ovActiveCamName.textContent = s.camera_source || 'Primary Feed';
    ovAttnZones.textContent = String(attnZones.length);
    ovTotalZonesMeta.textContent = `of ${entries.length} configured zones`;
    ovCritCount.textContent = String(activeAlerts.length);
    ovTotalActiveInc.textContent = `${critAlerts.length} critical · ${activeAlerts.filter(a => a.risk === 'high').length} high`;

    const gpu = s.gpu || {};
    const dg = s.diagnostics || {};
    const healthy = s.stream_status === 'live' || s.stream_status === 'paused';
    ovSysHealthVal.textContent = healthy ? 'HEALTHY' : String(s.stream_status || 'WARN').toUpperCase();
    ovSysHealthVal.className = `kpi-num mono ${healthy ? 'kpi-ok' : 'kpi-crit'}`;
    ovSysHealthMeta.textContent = gpu.using_gpu ? `${gpu.device_name} CUDA` : 'CPU Inference';

    ovHealthDev.textContent = gpu.using_gpu ? `CUDA (${gpu.device_name})` : 'CPU';
    ovHealthGpu.textContent = gpu.using_gpu ? `${Math.round(gpu.gpu_util_pct || 0)}% · ${Math.round(gpu.vram_used_mb || 0)}/${Math.round(gpu.vram_total_mb || 0)} MB` : 'CPU Only';
    ovHealthFps.textContent = `${Number(s.video_fps || 0).toFixed(1)} Video / ${Number(s.detection_fps || 0).toFixed(1)} Detect`;
    ovHealthStage.textContent = `${Number(s.inference_ms || 0).toFixed(1)} ms (${dg.inference_res || '1280'})`;
    ovHealthDet.textContent = `${s.backend || 'yolo'} · ${dg.sahi_active ? 'SAHI Active' : String(dg.tiling_mode || 'auto').toUpperCase()}`;

    // Trend Chart
    if (ovTrendChart && liveHistory.length > 0) {
      const slice = liveHistory.slice(-70);
      ovTrendChart.data.labels = slice.map(pt => pt.label);
      ovTrendChart.data.datasets = entries.map(([zn], i) => ({
        label: `Zone ${zn}`,
        data: slice.map(pt => (pt.zones[zn] ? pt.zones[zn].count : 0)),
        borderColor: PALETTE[i % PALETTE.length],
        backgroundColor: 'transparent',
        borderWidth: 2,
        tension: 0.25,
        pointRadius: 0,
      }));
      ovTrendChart.update('none');
    }

    // Severity Distribution Chart
    if (ovSevChart) {
      const counts = { normal: 0, moderate: 0, high: 0, critical: 0 };
      entries.forEach(([, z]) => {
        const k = String(z.risk || 'normal').toLowerCase();
        if (counts[k] !== undefined) counts[k] += 1;
      });
      activeAlerts.forEach(a => {
        const k = String(a.risk || 'moderate').toLowerCase();
        if (counts[k] !== undefined) counts[k] += 1;
      });
      ovSevChart.data.datasets[0].data = [counts.normal, counts.moderate, counts.high, counts.critical];
      ovSevChart.update('none');
    }

    // Zone Occupancy vs Baseline Comparison
    if (ovCompChart) {
      ovCompChart.data.labels = entries.map(([zn]) => `Zone ${zn}`);
      ovCompChart.data.datasets = [
        {
          label: 'Current People',
          data: entries.map(([, z]) => Number(z.count || 0)),
          backgroundColor: '#22D3EE',
        },
        {
          label: 'Baseline Avg',
          data: entries.map(([, z]) => Number(z.baseline_pop || 0)),
          backgroundColor: '#2DD4BF',
        },
      ];
      ovCompChart.update('none');
    }

    // Spatial Zone Map SVG
    const colorMap = { normal: '#22C55E', moderate: '#FBBF24', high: '#F97316', critical: '#EF4444' };
    ovZoneMapSvg.innerHTML = savedZones.map(spec => {
      const liveZ = zones[spec.name] || {};
      const col = colorMap[liveZ.risk || 'normal'] || '#22D3EE';
      const pts = spec.polygon.map(([x, y]) => `${(x * 160).toFixed(1)},${(y * 90).toFixed(1)}`).join(' ');
      const cx = (spec.polygon.reduce((a, p) => a + p[0], 0) / spec.polygon.length) * 160;
      const cy = (spec.polygon.reduce((a, p) => a + p[1], 0) / spec.polygon.length) * 90;
      return `
        <polygon points="${pts}" fill="${col}22" stroke="${col}" stroke-width="1.3" />
        <text x="${cx.toFixed(1)}" y="${cy.toFixed(1)}" text-anchor="middle" fill="#F1F5F9" font-size="6.5" font-weight="600">${esc(spec.name)} (${fmtNum(liveZ.count || 0)})</text>
      `;
    }).join('');

    ovZoneSummaryList.innerHTML = entries.length === 0
      ? '<div class="empty-state">No zone telemetry yet.</div>'
      : entries.map(([name, z]) => `
          <div class="ov-zone-item">
            <div>
              <strong>Zone ${esc(name)}</strong>
              <div class="muted-sm">${esc(densityLabel(z))} · ${Number(z.flow_speed || 0).toFixed(1)} ${esc(z.speed_unit || 'px/s')}</div>
            </div>
            <div style="text-align:right">
              <div class="mono"><strong>${fmtNum(z.count)}</strong></div>
              ${sevPill(z.risk)}
            </div>
          </div>
        `).join('');

    // Incident Timeline
    const recent = alerts.slice().sort((a, b) => (b.id || 0) - (a.id || 0)).slice(0, 12);
    ovTimeline.innerHTML = recent.length === 0
      ? '<div class="empty-state">No active or historical alerts.</div>'
      : recent.map(a => `
          <div class="tl-item ${esc(a.risk)}">
            <div class="tl-head">
              <strong>Zone ${esc(a.zone)}</strong>
              <span class="mono muted-sm">${fmtTime(a.ts)}</span>
              ${sevPill(a.risk)}
            </div>
            <div class="tl-msg">${esc(a.reason || a.message)}</div>
            <div class="btn-row">
              <span class="tag-pill">${esc(a.status)}</span>
              ${a.status === 'pending' ? `<button type="button" class="btn btn-xs" data-al-id="${a.id}" data-al-act="acknowledged">Acknowledge</button>` : ''}
              ${isActiveStatus(a.status) ? `<button type="button" class="btn btn-xs btn-primary" data-al-id="${a.id}" data-al-act="resolved">Resolve</button>` : ''}
            </div>
          </div>
        `).join('');
  }

  ovTimeline.addEventListener('click', async e => {
    const b = e.target.closest('button[data-al-id]');
    if (!b) return;
    await fetch(`/api/alerts/${b.dataset.alId}/${b.dataset.alAct}`, { method: 'POST' });
    tick();
  });

  // Playback Controls
  async function togglePlayPause() {
    if (activeReplay) {
      if (replayVideo.paused) await replayVideo.play();
      else replayVideo.pause();
      return;
    }
    const r = await fetch('/api/stream/toggle', { method: 'POST' });
    if (r.ok) {
      livePaused = Boolean((await r.json()).paused);
      updatePlayButtons();
      tick();
    }
  }

  function updatePlayButtons() {
    playPauseBtn.textContent = activeReplay
      ? (replayVideo.paused ? 'Play' : 'Pause')
      : (livePaused ? 'Play' : 'Pause');
    pausedBadge.hidden = !livePaused || Boolean(activeReplay);
  }

  playPauseBtn.addEventListener('click', togglePlayPause);
  fullscreenBtn.addEventListener('click', async () => {
    if (document.fullscreenElement === livePlayerShell) await document.exitFullscreen();
    else if (livePlayerShell.requestFullscreen) await livePlayerShell.requestFullscreen();
  });

  streamImg.addEventListener('error', () => {
    console.error('[CrowdSense] Live stream image load error', streamImg.src);
    if (!activeReplay && currentView === 'live') {
      setStreamLoading(false);
      if (!streamImg.complete || streamImg.naturalWidth === 0) {
        streamPlaceholder.hidden = false;
      }
    }
  });
  streamImg.addEventListener('load', () => {
    console.info('[CrowdSense] Video frame loaded:', `${streamImg.naturalWidth}x${streamImg.naturalHeight}`);
    streamPlaceholder.hidden = true;
    setStreamLoading(false);
    setStreamError('');
  });

  // Cameras & Video Upload
  async function refreshCameras() {
    try {
      const res = await fetch('/api/cameras');
      if (!res.ok) return;
      const body = await res.json();
      const opts = (body.sources || []).map(src =>
        `<option value="${esc(src.source)}">${esc(src.label)} (${esc(src.type)})</option>`
      ).join('');
      liveSourceSelect.innerHTML = '<option value="">Switch Source...</option>' + opts;
      setCameraSelect.innerHTML = opts;
      const cur = (latestState && latestState.camera_source) || '';
      if (cur && !switchInFlight) {
        const match = (body.sources || []).find(s => s.label === cur || String(s.source).endsWith(cur) || `Camera ${s.source}` === cur);
        if (match) {
          setCameraSelect.value = match.source;
          liveSourceSelect.value = match.source;
        }
      }
    } catch (_) {}
  }

  function exitReplayUiOnly() {
    if (!activeReplay) return;
    activeReplay = null;
    replayVideo.pause();
    replayVideo.removeAttribute('src');
    replayVideo.hidden = true;
    replaySeekWrap.hidden = true;
    replaySelect.value = '';
    streamCanvasBox.hidden = false;
    overlayButtons.forEach(b => { b.disabled = false; });
    updatePlayButtons();
  }

  async function waitForBackendSourceReady(reqSeq, prevFrameSeq, token, timeoutMs = 12000) {
    const start = Date.now();
    while (Date.now() - start < timeoutMs) {
      if (token !== switchToken) return { aborted: true };
      try {
        const res = await fetch('/api/state');
        if (res.ok) {
          const st = await res.json();
          latestState = st;
          if (st.active_source_seq >= reqSeq) {
            if (st.stream_status === 'error' || st.source_error) {
              return { ok: false, error: st.source_error || 'Failed to load selected source.', state: st };
            }
            if (st.frame_seq > prevFrameSeq) {
              return { ok: true, state: st };
            }
          }
        }
      } catch (_) {}
      await new Promise(r => setTimeout(r, 110));
    }
    return { ok: false, error: 'Timed out waiting for the first decoded frame of the new video.' };
  }

  async function switchSource(source) {
    if (!source) return;
    const myToken = ++switchToken;
    switchInFlight = true;
    const shortName = source.split('/').pop();
    console.info('[CrowdSense] Source selected:', source);

    setStreamError('');
    setStreamLoading(true, `Loading ${shortName}...`);
    liveUploadStatus.textContent = `Switching to ${shortName}...`;
    if (setSourceMsg) {
      setSourceMsg.className = 'form-feedback';
      setSourceMsg.textContent = `Switching to ${shortName}...`;
    }

    try {
      const res = await fetch('/api/cameras/switch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source }),
      });
      const body = await res.json().catch(() => ({}));
      console.info('[CrowdSense] Switch API response:', res.status, body);

      if (myToken !== switchToken) return;

      if (!res.ok) {
        const err = body.detail || `Failed to switch source (${res.status}).`;
        console.error('[CrowdSense] Source switch rejected:', err);
        setStreamLoading(false);
        setStreamError(err);
        liveUploadStatus.textContent = err;
        if (setSourceMsg) {
          setSourceMsg.className = 'form-feedback err';
          setSourceMsg.textContent = err;
        }
        return;
      }

      exitReplayUiOnly();
      const ready = await waitForBackendSourceReady(Number(body.seq || 0), Number(body.prev_frame_seq || 0), myToken);
      if (myToken !== switchToken || ready.aborted) return;

      if (!ready.ok) {
        console.error('[CrowdSense] Source failed during initialization:', ready.error);
        setStreamLoading(false);
        setStreamError(ready.error);
        liveUploadStatus.textContent = ready.error;
        if (setSourceMsg) {
          setSourceMsg.className = 'form-feedback err';
          setSourceMsg.textContent = ready.error;
        }
        return;
      }

      livePaused = Boolean(ready.state && ready.state.paused);
      updatePlayButtons();
      if (ready.state && currentView === 'live') renderLive(ready.state, false);
      reconnectLiveStream(`switch-${body.seq}`);
      // Safety check: if browser cached/completed image synchronously, clear loading spinner promptly
      setTimeout(() => {
        if (myToken === switchToken && streamImg.complete && streamImg.naturalWidth > 0) {
          setStreamLoading(false);
        }
      }, 250);

      liveUploadStatus.textContent = `Playing ${shortName}`;
      if (setSourceMsg) {
        setSourceMsg.className = 'form-feedback ok';
        setSourceMsg.textContent = `Switched active source to ${shortName}.`;
      }
      tick();
    } catch (err) {
      if (myToken !== switchToken) return;
      console.error('[CrowdSense] Source switch network error:', err);
      setStreamLoading(false);
      setStreamError('Network error while switching video source.');
      liveUploadStatus.textContent = 'Switch failed.';
    } finally {
      if (myToken === switchToken) switchInFlight = false;
    }
  }

  liveSourceSelect.addEventListener('change', () => {
    if (liveSourceSelect.value) switchSource(liveSourceSelect.value);
  });
  setSwitchCamBtn.addEventListener('click', () => switchSource(setCameraSelect.value));

  async function handleVideoUpload(fileInput, statusEl) {
    const file = fileInput.files && fileInput.files[0];
    if (!file) return;
    const myToken = ++switchToken;
    switchInFlight = true;
    statusEl.textContent = `Uploading ${file.name}...`;
    setStreamError('');
    setStreamLoading(true, `Uploading ${file.name}...`);
    try {
      const res = await fetch(`/api/videos/upload?filename=${encodeURIComponent(file.name)}&activate=true`, {
        method: 'POST',
        body: file,
      });
      const body = await res.json().catch(() => ({}));
      if (myToken !== switchToken) return;
      if (!res.ok) {
        const err = body.detail || 'Upload failed.';
        setStreamLoading(false);
        setStreamError(err);
        statusEl.textContent = err;
        return;
      }
      statusEl.textContent = `Loaded ${body.filename}`;
      exitReplayUiOnly();
      if (body.activated && body.seq) {
        setStreamLoading(true, `Decoding ${body.filename}...`);
        const ready = await waitForBackendSourceReady(Number(body.seq), Number(body.prev_frame_seq || 0), myToken);
        if (myToken !== switchToken || ready.aborted) return;
        if (!ready.ok) {
          setStreamLoading(false);
          setStreamError(ready.error);
          statusEl.textContent = ready.error;
          return;
        }
        reconnectLiveStream(`upload-${body.seq}`);
      }
      await refreshCameras();
      tick();
    } catch (_) {
      setStreamLoading(false);
      statusEl.textContent = 'Upload failed.';
    } finally {
      if (myToken === switchToken) switchInFlight = false;
    }
  }

  liveVideoUpload.addEventListener('change', () => handleVideoUpload(liveVideoUpload, liveUploadStatus));
  setVideoUpload.addEventListener('change', () => handleVideoUpload(setVideoUpload, setSourceMsg));

  // Replay selector
  async function refreshReplays() {
    try {
      const res = await fetch('/api/replays');
      if (!res.ok) return;
      const body = await res.json();
      const prev = replaySelect.value;
      replaySelect.innerHTML = ['<option value="">Live Pipeline</option>']
        .concat((body.replays || []).map(r => `<option value="${esc(r.name)}">Replay: ${esc(r.name)}</option>`))
        .join('');
      if (prev && (body.replays || []).some(r => r.name === prev)) replaySelect.value = prev;
    } catch (_) {}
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
      overlayButtons.forEach(b => { b.disabled = false; });
      syncActiveStreams();
      updatePlayButtons();
      return;
    }
    const res = await fetch(`/api/replays/${encodeURIComponent(name)}/data`);
    if (!res.ok) return;
    activeReplay = { name, data: await res.json() };
    overlayButtons.forEach(b => { b.disabled = true; });
    streamImg.removeAttribute('src');
    streamCanvasBox.hidden = true;
    streamPlaceholder.hidden = true;
    replayVideo.hidden = false;
    replaySeekWrap.hidden = false;
    replayVideo.src = `/api/replays/${encodeURIComponent(name)}/video`;
    updatePlayButtons();
  });

  replayVideo.addEventListener('timeupdate', () => {
    if (!activeReplay || !activeReplay.data) return;
    const frames = activeReplay.data.frames || [];
    if (frames.length === 0) return;
    const t = replayVideo.currentTime || 0;
    let best = 0;
    for (let i = 0; i < frames.length; i++) {
      if (frames[i].time_s <= t) best = i;
      else break;
    }
    const f = frames[best];
    renderLive({ zones: f.zones || {}, camera_source: `Replay: ${activeReplay.name}`, video_fps: activeReplay.data.fps || 0, detection_fps: activeReplay.data.fps || 0, calibration: latestState ? latestState.calibration : {} }, true);
    if (!seekingReplay && Number.isFinite(replayVideo.duration) && replayVideo.duration > 0) {
      replaySeek.max = String(replayVideo.duration);
      replaySeek.value = String(t);
      replayTimeLabel.textContent = `${fmtDur(t)} / ${fmtDur(replayVideo.duration)}`;
    }
  });
  replaySeek.addEventListener('input', () => { seekingReplay = true; replayVideo.currentTime = Number(replaySeek.value) || 0; });
  replaySeek.addEventListener('change', () => { seekingReplay = false; });

  // 3. ZONE MANAGEMENT & CALIBRATION
  function setZoneToolMode(mode) {
    zoneToolMode = mode;
    modeZoneBtn.classList.toggle('active', mode === 'zone');
    modeCalBtn.classList.toggle('active', mode === 'calibrate');
    zoneEditorPanel.hidden = mode !== 'zone';
    calibrationPanel.hidden = mode !== 'calibrate';
    zoneCanvasInstruction.textContent = mode === 'zone'
      ? 'Click points on the video frame to draw a new zone or adjust the selected zone.'
      : 'Click 4 floor corners (homography) or 2 reference endpoints on the video frame.';
    renderCanvasSvg();
  }

  modeZoneBtn.addEventListener('click', () => setZoneToolMode('zone'));
  modeCalBtn.addEventListener('click', () => setZoneToolMode('calibrate'));

  function renderCanvasSvg() {
    const activePts = zoneToolMode === 'zone' ? draftPoints : calDraftPoints;
    drawPointCount.textContent = `${activePts.length} point${activePts.length === 1 ? '' : 's'} plotted`;
    const existing = savedZones.map(z => {
      const pts = z.polygon.map(([x, y]) => `${(x * 100).toFixed(2)},${(y * 100).toFixed(2)}`).join(' ');
      const stroke = z.name === editingZoneName ? '#FBBF24' : '#22D3EE';
      return `<polygon points="${pts}" fill="rgba(34,211,238,0.09)" stroke="${stroke}" stroke-width="0.45" stroke-dasharray="1.5,1"/>`;
    }).join('');
    const dStr = activePts.map(([x, y]) => `${(x * 100).toFixed(2)},${(y * 100).toFixed(2)}`).join(' ');
    const strokeCol = zoneToolMode === 'zone' ? '#22C55E' : '#2DD4BF';
    const fillCol = zoneToolMode === 'zone' ? 'rgba(34,197,94,0.2)' : 'rgba(45,212,191,0.2)';
    const shape = activePts.length >= 3
      ? `<polygon points="${dStr}" fill="${fillCol}" stroke="${strokeCol}" stroke-width="0.6"/>`
      : activePts.length === 2
        ? `<polyline points="${dStr}" fill="none" stroke="${strokeCol}" stroke-width="0.6"/>`
        : '';
    const dots = activePts.map(([x, y], i) =>
      `<circle cx="${(x * 100).toFixed(2)}" cy="${(y * 100).toFixed(2)}" r="1.2" fill="${strokeCol}"/><text x="${(x * 100 + 1.5).toFixed(2)}" y="${(y * 100).toFixed(2)}" fill="#F1F5F9" font-size="3">${i + 1}</text>`
    ).join('');
    zoneDrawSvg.innerHTML = existing + shape + dots;
  }

  zoneDrawSvg.addEventListener('click', e => {
    const r = zoneDrawSvg.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    const pt = [Number(Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)).toFixed(4)), Number(Math.max(0, Math.min(1, (e.clientY - r.top) / r.height)).toFixed(4))];
    if (zoneToolMode === 'zone') draftPoints.push(pt);
    else {
      const maxPts = calModeSelect.value === 'reference_scale' ? 2 : 4;
      if (calDraftPoints.length >= maxPts) calDraftPoints = [];
      calDraftPoints.push(pt);
    }
    renderCanvasSvg();
  });

  undoPointBtn.addEventListener('click', () => {
    if (zoneToolMode === 'zone') draftPoints.pop();
    else calDraftPoints.pop();
    renderCanvasSvg();
  });
  clearPointsBtn.addEventListener('click', () => {
    if (zoneToolMode === 'zone') draftPoints = [];
    else calDraftPoints = [];
    renderCanvasSvg();
  });

  function resetZoneForm() {
    editingZoneName = null;
    zoneFormHeading.textContent = 'Create Zone (Auto AI Thresholds)';
    zoneNameInput.value = '';
    zoneNameInput.disabled = false;
    zoneAreaInput.value = '';
    zoneLimitInput.value = '';
    deleteZoneBtn.hidden = true;
    draftPoints = [];
    zoneFormMsg.textContent = '';
    renderCanvasSvg();
  }
  newZoneResetBtn.addEventListener('click', resetZoneForm);

  zoneForm.addEventListener('submit', async e => {
    e.preventDefault();
    const name = zoneNameInput.value.trim();
    const areaRaw = zoneAreaInput.value.trim();
    const limRaw = zoneLimitInput.value.trim();
    const payload = {
      polygon: draftPoints.length >= 3 ? draftPoints : undefined,
      area_sqm: areaRaw ? Number(areaRaw) : null,
      limit: limRaw ? Number(limRaw) : null,
      clear_area_sqm: areaRaw === '',
    };
    const res = editingZoneName
      ? await fetch(`/api/zones/${encodeURIComponent(editingZoneName)}`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) })
      : await fetch('/api/zones', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name, polygon: draftPoints, limit: limRaw ? Number(limRaw) : null, area_sqm: areaRaw ? Number(areaRaw) : null }) });
    const body = await res.json();
    zoneFormMsg.className = res.ok ? 'form-feedback ok' : 'form-feedback err';
    if (!res.ok) { zoneFormMsg.textContent = body.detail || 'Error saving zone.'; return; }
    zoneFormMsg.textContent = `Saved zone ${body.zone.name}.`;
    await refreshZones();
    tick();
  });

  deleteZoneBtn.addEventListener('click', async () => {
    if (!editingZoneName) return;
    if ((await fetch(`/api/zones/${encodeURIComponent(editingZoneName)}`, { method: 'DELETE' })).ok) {
      resetZoneForm();
      await refreshZones();
      tick();
    }
  });

  calModeSelect.addEventListener('change', () => {
    const m = calModeSelect.value;
    calHomogFields.hidden = m !== 'homography';
    calScaleFields.hidden = m !== 'reference_scale';
  });

  async function loadCalibration() {
    try {
      const res = await fetch('/api/calibration');
      if (!res.ok) return;
      const c = await res.json();
      calBadge.textContent = c.is_calibrated ? `Calibrated (${c.mode})` : 'Uncalibrated';
      calBadge.classList.toggle('calibrated', Boolean(c.is_calibrated));
      if (c.mode) calModeSelect.value = c.mode;
      calHomogFields.hidden = calModeSelect.value !== 'homography';
      calScaleFields.hidden = calModeSelect.value !== 'reference_scale';
      if (c.width_m) calWidthM.value = String(c.width_m);
      if (c.height_m) calHeightM.value = String(c.height_m);
      if (c.ref_distance_m) calRefDistM.value = String(c.ref_distance_m);
      calDraftPoints = (c.image_points || c.ref_points || []).map(p => [Number(p[0]), Number(p[1])]);
      if (zoneToolMode === 'calibrate') renderCanvasSvg();
    } catch (_) {}
  }

  calibrationForm.addEventListener('submit', async e => {
    e.preventDefault();
    const mode = calModeSelect.value;
    const payload = { mode };
    if (mode === 'homography') {
      payload.image_points = calDraftPoints;
      payload.width_m = Number(calWidthM.value);
      payload.height_m = Number(calHeightM.value);
    } else if (mode === 'reference_scale') {
      payload.ref_points = calDraftPoints;
      payload.ref_distance_m = Number(calRefDistM.value);
    }
    const res = await fetch('/api/calibration', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
    const body = await res.json();
    calFormMsg.className = res.ok ? 'form-feedback ok' : 'form-feedback err';
    if (!res.ok) { calFormMsg.textContent = body.detail || 'Calibration failed.'; return; }
    calFormMsg.textContent = body.is_calibrated ? 'Ground-plane calibration active.' : 'Calibration cleared (relative mode).';
    loadCalibration();
    tick();
  });

  async function refreshZones() {
    try {
      const res = await fetch('/api/zones');
      if (!res.ok) return;
      savedZones = (await res.json()).zones || [];
      renderCanvasSvg();
      renderZoneTable();
    } catch (_) {}
  }

  function renderZoneTrendChart() {
    if (!zoneTrendChart || liveHistory.length === 0) return;
    const live = (latestState && latestState.zones) || {};
    const names = savedZones.length ? savedZones.map(s => s.name) : Object.keys(live);
    const slice = liveHistory.slice(-45);
    zoneTrendChart.data.labels = slice.map(pt => pt.label);
    zoneTrendChart.data.datasets = names.map((zn, i) => ({
      label: `Zone ${zn}`,
      data: slice.map(pt => (pt.zones[zn] ? pt.zones[zn].count : 0)),
      borderColor: PALETTE[i % PALETTE.length],
      borderWidth: 1.8,
      pointRadius: 0,
    }));
    zoneTrendChart.update('none');
  }

  function renderZoneTable() {
    const live = (latestState && latestState.zones) || {};
    if (savedZones.length === 0) {
      zoneTableBody.innerHTML = '<tr><td colspan="9" class="empty-cell">No zones configured.</td></tr>';
      return;
    }
    zoneTableBody.innerHTML = savedZones.map(spec => {
      const z = live[spec.name] || {};
      const areaTxt = z.area_sqm ? `${z.area_sqm} m²` : (spec.area_sqm ? `${spec.area_sqm} m²` : 'Uncalibrated');
      const occ = Math.max(0, Math.min(100, Math.round(Number(z.occupancy_pct || 0))));
      return `
        <tr>
          <td><strong>Zone ${esc(spec.name)}</strong></td>
          <td class="mono">${fmtNum(z.count || 0)}</td>
          <td class="mono">${areaTxt}</td>
          <td>
            <div class="mono">${esc(densityLabel(z))}</div>
            <div class="zm-bar-track" style="max-width:110px;margin:3px 0 0;"><div class="zm-bar-fill" style="width:${occ}%"></div></div>
          </td>
          <td class="mono">${Math.round(Number(z.local_concentration || 0) * 100)}%</td>
          <td class="mono">${Number(z.flow_speed || 0).toFixed(2)} ${esc(z.speed_unit || 'px/s')}</td>
          <td class="mono">${Number(z.density_slope || 0).toFixed(3)}/s</td>
          <td>${sevPill(z.risk)}</td>
          <td>
            <div class="btn-row">
              <button type="button" class="btn btn-xs" data-edit-zone="${esc(spec.name)}">Edit</button>
              <button type="button" class="btn btn-xs btn-danger" data-del-zone="${esc(spec.name)}">Delete</button>
            </div>
          </td>
        </tr>
      `;
    }).join('');
  }

  zoneTableBody.addEventListener('click', async e => {
    const eb = e.target.closest('button[data-edit-zone]');
    if (eb) {
      const spec = savedZones.find(z => z.name === eb.dataset.editZone);
      if (!spec) return;
      setZoneToolMode('zone');
      editingZoneName = spec.name;
      zoneFormHeading.textContent = `Edit Zone ${spec.name}`;
      zoneNameInput.value = spec.name;
      zoneNameInput.disabled = true;
      zoneAreaInput.value = spec.area_sqm ?? '';
      zoneLimitInput.value = spec.limit ?? '';
      deleteZoneBtn.hidden = false;
      draftPoints = spec.polygon.map(p => [Number(p[0]), Number(p[1])]);
      renderCanvasSvg();
      return;
    }
    const db = e.target.closest('button[data-del-zone]');
    if (db && (await fetch(`/api/zones/${encodeURIComponent(db.dataset.delZone)}`, { method: 'DELETE' })).ok) {
      if (editingZoneName === db.dataset.delZone) resetZoneForm();
      await refreshZones();
      tick();
    }
  });

  // 4. INCIDENT CENTRE
  function renderIncidentCentre() {
    const alerts = (latestState && latestState.alerts) || [];
    const activeList = alerts.filter(a => isActiveStatus(a.status));
    const crit = activeList.filter(a => a.risk === 'critical').length;
    const high = activeList.filter(a => a.risk === 'high').length;
    const mod = activeList.filter(a => a.risk === 'moderate').length;
    const resolved = alerts.length - activeList.length;

    incActiveCount.textContent = String(activeList.length);
    incCritCount.textContent = String(crit);
    incHighCount.textContent = String(high);
    incModCount.textContent = String(mod);
    incResCount.textContent = String(resolved);
    incSummaryLine.textContent = `${activeList.length} active · ${resolved} resolved/historical`;

    const sf = incStatusFilter.value;
    const sevf = incSevFilter.value;
    const rows = alerts.slice().sort((a, b) => (b.id || 0) - (a.id || 0)).filter(a => {
      if (sf === 'active' && !isActiveStatus(a.status)) return false;
      if (sf === 'resolved' && isActiveStatus(a.status)) return false;
      if (sevf !== 'all' && String(a.risk || '').toLowerCase() !== sevf) return false;
      return true;
    });

    incidentTableBody.innerHTML = rows.length === 0
      ? '<tr><td colspan="8" class="empty-cell">No incidents matching filter.</td></tr>'
      : rows.map(a => {
          const act = isActiveStatus(a.status);
          const densStr = a.density_sqm ? `${Number(a.density_sqm).toFixed(2)} p/m²` : `${Number(a.occupancy_pct || 0).toFixed(0)}% rel`;
          return `
            <tr class="${a.id === selectedIncidentId ? 'row-sel' : ''} ${act ? '' : 'row-done'}" data-inc-id="${a.id}">
              <td class="mono">#${a.id}</td>
              <td>${sevPill(a.risk)}</td>
              <td>${esc(a.zone)}</td>
              <td class="mono">${a.count !== null && a.count !== undefined ? `${fmtNum(a.count)} · ${densStr}` : '--'}</td>
              <td class="mono">${fmtTime(a.ts)}</td>
              <td class="inc-reason-cell">${esc(a.reason || a.message)}</td>
              <td><span class="tag-pill">${esc(a.status)}</span></td>
              <td>
                <div class="btn-row">
                  ${a.status === 'pending' ? `<button type="button" class="btn btn-xs" data-inc-act="acknowledged" data-id="${a.id}">Ack</button>` : ''}
                  ${act ? `<button type="button" class="btn btn-xs btn-primary" data-inc-act="resolved" data-id="${a.id}">Resolve</button>` : ''}
                </div>
              </td>
            </tr>
          `;
        }).join('');

    const sel = alerts.find(a => a.id === selectedIncidentId) || rows[0];
    if (sel) {
      const m = sel.supporting_metrics || {};
      const metricsHtml = Object.keys(m).length
        ? `<div class="stat-list">${Object.entries(m).map(([k, v]) => `<div class="stat-row"><span>${esc(k)}</span><strong class="mono">${v === null || v === undefined || v === '' ? '--' : esc(v)}</strong></div>`).join('')}</div>`
        : '';
      const thumb = sel.has_frame ? `<img class="evidence-img" src="/api/alerts/${sel.id}/frame" alt="Incident snapshot">` : '';
      incidentEvidence.innerHTML = `
        <h3>Incident #${sel.id} · ${sevPill(sel.risk)}</h3>
        <p class="muted-sm">${esc(sel.message)} · ${fmtTime(sel.ts)}</p>
        ${thumb}
        ${metricsHtml}
      `;
    } else {
      incidentEvidence.innerHTML = '<h3>Incident Evidence</h3><p class="muted-sm">Select an incident row to inspect evidence.</p>';
    }
  }

  [incStatusFilter, incSevFilter].forEach(el => el.addEventListener('change', renderIncidentCentre));
  incidentTableBody.addEventListener('click', async e => {
    const btn = e.target.closest('button[data-inc-act]');
    if (btn) {
      e.stopPropagation();
      await fetch(`/api/alerts/${btn.dataset.id}/${btn.dataset.incAct}`, { method: 'POST' });
      tick();
      return;
    }
    const tr = e.target.closest('tr[data-inc-id]');
    if (tr) { selectedIncidentId = Number(tr.dataset.incId); renderIncidentCentre(); }
  });

  // 5. ANALYTICS (DB-backed)
  async function refreshAnalytics() {
    try {
      const res = await fetch(`/api/analytics?window_s=${analyticsWindowSec}`);
      if (!res.ok) return;
      const data = await res.json();
      const samples = data.samples || [];
      const baselines = data.baselines || {};

      const zoneNames = Array.from(new Set(samples.map(s => s.zone)));
      const byTime = {};
      samples.forEach(row => {
        const key = fmtTime(row.ts);
        if (!byTime[key]) byTime[key] = {};
        byTime[key][row.zone] = row;
      });
      const labels = Object.keys(byTime).slice(-90);

      if (anPopChart) {
        anPopChart.data.labels = labels;
        anPopChart.data.datasets = zoneNames.map((z, i) => ({
          label: `Zone ${z}`,
          data: labels.map(t => (byTime[t][z] ? byTime[t][z].count : null)),
          borderColor: PALETTE[i % PALETTE.length],
          borderWidth: 2,
          pointRadius: 0,
        }));
        anPopChart.update('none');
      }

      if (anDensChart) {
        anDensChart.data.labels = labels;
        anDensChart.data.datasets = zoneNames.map((z, i) => ({
          label: `Zone ${z}`,
          data: labels.map(t => {
            const r = byTime[t][z];
            if (!r) return null;
            return r.density_sqm !== null ? r.density_sqm : r.relative_conc;
          }),
          borderColor: PALETTE[i % PALETTE.length],
          backgroundColor: `${PALETTE[i % PALETTE.length]}22`,
          fill: true,
          borderWidth: 2,
          pointRadius: 0,
        }));
        anDensChart.update('none');
      }

      if (anZoneCompChart) {
        anZoneCompChart.data.labels = zoneNames.map(z => `Zone ${z}`);
        anZoneCompChart.data.datasets = [
          {
            label: 'Peak Pop',
            data: zoneNames.map(z => Math.max(0, ...samples.filter(s => s.zone === z).map(s => s.count))),
            backgroundColor: '#22D3EE',
          },
          {
            label: 'Baseline Avg',
            data: zoneNames.map(z => (baselines[z] ? baselines[z].pop_ema : 0)),
            backgroundColor: '#2DD4BF',
          },
        ];
        anZoneCompChart.update('none');
      }

      if (anSpeedIncChart) {
        anSpeedIncChart.data.labels = labels;
        anSpeedIncChart.data.datasets = zoneNames.map((z, i) => ({
          label: `Speed ${z}`,
          data: labels.map(t => (byTime[t][z] ? byTime[t][z].speed : null)),
          borderColor: PALETTE[i % PALETTE.length],
          borderWidth: 1.8,
          pointRadius: 0,
        }));
        anSpeedIncChart.update('none');
      }

      if (anIncHistChart) {
        const alerts = (latestState && latestState.alerts) || [];
        const zoneSet = new Set(savedZones.map(s => s.name));
        const allZones = Array.from(new Set([...zoneNames, ...alerts.map(a => a.zone)]));
        anIncHistChart.data.labels = allZones.map(z => (zoneSet.has(z) || zoneNames.includes(z) ? `Zone ${z}` : z));
        anIncHistChart.data.datasets = [
          { label: 'Moderate', data: allZones.map(z => alerts.filter(a => a.zone === z && a.risk === 'moderate').length), backgroundColor: '#FBBF24' },
          { label: 'High', data: allZones.map(z => alerts.filter(a => a.zone === z && a.risk === 'high').length), backgroundColor: '#F97316' },
          { label: 'Critical', data: allZones.map(z => alerts.filter(a => a.zone === z && a.risk === 'critical').length), backgroundColor: '#EF4444' },
        ];
        anIncHistChart.update('none');
      }

      anSummaryBody.innerHTML = zoneNames.length === 0
        ? '<tr><td colspan="7" class="empty-cell">No persisted telemetry in window yet.</td></tr>'
        : zoneNames.map(z => {
            const zs = samples.filter(s => s.zone === z);
            const peakCount = Math.max(0, ...zs.map(s => s.count));
            const peakDens = Math.max(0, ...zs.map(s => s.density_sqm !== null ? s.density_sqm : s.relative_conc));
            const unit = zs.some(s => s.density_sqm !== null) ? 'p/m²' : 'rel.';
            const b = baselines[z] || {};
            const hrEntries = Object.entries(b.hourly_peaks || {});
            const bestHr = hrEntries.length ? hrEntries.sort((a, c) => c[1] - a[1])[0] : null;
            return `
              <tr>
                <td><strong>Zone ${esc(z)}</strong></td>
                <td class="mono">${b.samples || zs.length}</td>
                <td class="mono">${b.pop_ema !== undefined ? b.pop_ema : '--'}</td>
                <td class="mono">${fmtNum(peakCount)}</td>
                <td class="mono">${peakDens.toFixed(2)} ${unit}</td>
                <td class="mono">${b.speed_ema !== undefined ? b.speed_ema : '--'}</td>
                <td class="mono">${bestHr ? `${bestHr[0]}:00 (${fmtNum(bestHr[1])})` : '--'}</td>
              </tr>
            `;
          }).join('');
    } catch (_) {}
  }

  anRangeGroup.addEventListener('click', e => {
    const b = e.target.closest('button[data-sec]');
    if (!b) return;
    analyticsWindowSec = Number(b.dataset.sec) || 0;
    anRangeGroup.querySelectorAll('button').forEach(x => x.classList.toggle('active', x === b));
    refreshAnalytics();
  });

  // 6. SETTINGS
  async function loadSettings() {
    try {
      const res = await fetch('/api/config');
      if (!res.ok) return;
      const c = await res.json();
      document.getElementById('cfgAutoModSqm').value = c.auto_moderate_sqm;
      document.getElementById('cfgAutoHighSqm').value = c.auto_high_sqm;
      document.getElementById('cfgAutoCritSqm').value = c.auto_critical_sqm;
      document.getElementById('cfgPersistS').value = c.auto_min_persist_s;
      document.getElementById('cfgDeescS').value = c.auto_deescalate_s;
      document.getElementById('cfgCooldownS').value = c.alert_cooldown_s;
      document.getElementById('cfgDetectEvery').value = c.detect_every_n;
      document.getElementById('cfgDetConf').value = c.conf;
      document.getElementById('cfgNotifSev').value = c.notifications_min_severity || 'moderate';
    } catch (_) {}
  }

  settingsForm.addEventListener('submit', async e => {
    e.preventDefault();
    const payload = {
      auto_moderate_sqm: Number(document.getElementById('cfgAutoModSqm').value),
      auto_high_sqm: Number(document.getElementById('cfgAutoHighSqm').value),
      auto_critical_sqm: Number(document.getElementById('cfgAutoCritSqm').value),
      auto_min_persist_s: Number(document.getElementById('cfgPersistS').value),
      auto_deescalate_s: Number(document.getElementById('cfgDeescS').value),
      alert_cooldown_s: Number(document.getElementById('cfgCooldownS').value),
      detect_every_n: Number(document.getElementById('cfgDetectEvery').value),
      conf: Number(document.getElementById('cfgDetConf').value),
      notifications_min_severity: document.getElementById('cfgNotifSev').value,
    };
    const res = await fetch('/api/config', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
    const body = await res.json();
    setFormMsg.className = res.ok ? 'form-feedback ok' : 'form-feedback err';
    setFormMsg.textContent = res.ok ? 'Intelligence and detection policies saved.' : (body.detail || 'Error saving settings.');
  });

  // Sound notification
  soundToggle.addEventListener('click', () => {
    soundEnabled = !soundEnabled;
    soundToggle.setAttribute('aria-pressed', String(soundEnabled));
    soundToggle.textContent = soundEnabled ? 'Sound On' : 'Sound Off';
  });

  function checkSound(alerts) {
    const maxId = alerts.reduce((mx, a) => Math.max(mx, Number(a.id) || 0), 0);
    if (highestSeenAlertId === null) { highestSeenAlertId = maxId; return; }
    const hit = alerts.some(a => (a.id || 0) > highestSeenAlertId && (a.risk === 'high' || a.risk === 'critical') && a.status === 'pending');
    highestSeenAlertId = Math.max(highestSeenAlertId, maxId);
    if (hit && soundEnabled) {
      try {
        const Ctor = window.AudioContext || window.webkitAudioContext;
        if (!audioCtx) audioCtx = new Ctor();
        const o = audioCtx.createOscillator(), g = audioCtx.createGain();
        o.frequency.value = 720; g.gain.value = 0.05;
        o.connect(g); g.connect(audioCtx.destination);
        o.start(); o.stop(audioCtx.currentTime + 0.14);
      } catch (_) {}
    }
  }

  // Global polling
  function updateChrome(s) {
    const st = String(s.stream_status || 'live');
    const gpu = s.gpu || {};
    const cal = s.calibration || {};
    const dg = s.diagnostics || {};
    const offline = st === 'disconnected' || st === 'ended';

    topbarCamPill.textContent = s.camera_source || 'Camera 01';
    topModeBadge.textContent = dg.sahi_active ? `SAHI ${dg.tile_count || ''}T` : `YOLO ${String(dg.tiling_mode || 'auto').toUpperCase()}`;
    topSysDot.className = 'status-dot ' + (offline ? 'dot-err' : (s.paused ? 'dot-warn' : ''));
    topSysText.textContent = offline ? 'Offline' : (s.paused ? 'Paused' : 'Operational');
    topFps.textContent = `${Number(s.video_fps || 0).toFixed(1)} / ${Number(s.detection_fps || 0).toFixed(1)}`;
    topInfer.textContent = `${Number(s.inference_ms || 0).toFixed(1)} ms`;
    topVram.textContent = gpu.using_gpu && gpu.vram_used_mb ? `${Math.round(gpu.vram_used_mb)}/${Math.round(gpu.vram_total_mb)} MB` : 'CPU';

    sideMonDot.className = 'status-dot ' + (s.paused ? 'dot-warn' : '');
    sideMonText.textContent = s.paused ? 'Paused' : 'Active';
    sideConnDot.className = 'status-dot';
    sideConnText.textContent = 'Connected';
    sideCamDot.className = 'status-dot ' + (offline ? 'dot-err' : '');
    sideCamText.textContent = s.camera_source || 'Camera 01';
    sideGpuDot.className = 'status-dot ' + (gpu.using_gpu ? '' : 'dot-warn');
    sideGpuText.textContent = gpu.using_gpu ? `CUDA ${Math.round(gpu.gpu_util_pct || 0)}%` : 'CPU Mode';
    sideCalDot.className = 'status-dot ' + (cal.is_calibrated ? '' : 'dot-warn');
    sideHealthText.textContent = offline ? 'Degraded' : 'Healthy';
    sideCalText.textContent = cal.is_calibrated ? `Calibrated (${cal.mode})` : 'Uncalibrated (Relative)';

    if (currentView === 'settings') {
      setDevHealth.textContent = gpu.using_gpu ? `CUDA (${gpu.device_name})` : 'CPU';
      setGpuHealth.textContent = gpu.using_gpu ? `${Math.round(gpu.gpu_util_pct || 0)}% · ${Math.round(gpu.vram_used_mb || 0)}/${Math.round(gpu.vram_total_mb || 0)} MB` : 'N/A';
      setFpsHealth.textContent = `${Number(s.video_fps || 0).toFixed(1)} / ${Number(s.detection_fps || 0).toFixed(1)} FPS`;
      setCalHealth.textContent = cal.is_calibrated ? `Active (${cal.mode})` : 'Uncalibrated';
    }

    const activeInc = (s.alerts || []).filter(a => isActiveStatus(a.status)).length;
    navIncBadge.hidden = activeInc === 0;
    navIncBadge.textContent = String(activeInc);
  }

  async function tick() {
    try {
      const res = await fetch('/api/state');
      if (!res.ok) return;
      const s = await res.json();
      latestState = s;
      livePaused = Boolean(s.paused);
      updateChrome(s);
      updatePlayButtons();
      checkSound(s.alerts || []);

      const nowLabel = fmtTime(Date.now() / 1000);
      const snap = {};
      Object.entries(s.zones || {}).forEach(([zn, z]) => { snap[zn] = { count: z.count }; });
      if (Object.keys(snap).length) {
        liveHistory.push({ ts: Date.now() / 1000, label: nowLabel, zones: snap });
        if (liveHistory.length > 240) liveHistory.shift();
      }

      if (currentView === 'live' && !activeReplay) {
        renderLive(s, false);
        if (s.source_error && !switchInFlight) setStreamError(s.source_error);
      }
      if (currentView === 'overview') renderOverview(s);
      if (currentView === 'zones') { renderZoneTable(); renderZoneTrendChart(); }
      if (currentView === 'incidents') renderIncidentCentre();
    } catch (_) {
      topSysDot.className = 'status-dot dot-err';
      topSysText.textContent = 'Disconnected';
      sideConnDot.className = 'status-dot dot-err';
      sideConnText.textContent = 'Offline';
    }
  }

  // Initialize Live Monitoring immediately on startup!
  syncActiveStreams();
  refreshZones();
  refreshCameras();
  refreshReplays();
  loadCalibration();
  setInterval(tick, 1000);
  setInterval(refreshReplays, 10000);
  setInterval(() => { if (currentView === 'analytics') refreshAnalytics(); }, 5000);
  tick();
})();
