(() => {
  const MAX_POINTS = 60;
  const PALETTE = ['#58a6ff', '#3fb950', '#e3a82b', '#f778ba', '#a371f7', '#79c0ff'];

  const connDot = document.getElementById('connDot');
  const connText = document.getElementById('connText');
  const metricBackend = document.getElementById('metricBackend');
  const metricFps = document.getElementById('metricFps');
  const metricInfer = document.getElementById('metricInfer');
  const metricTotal = document.getElementById('metricTotal');
  const zoneLimitLabel = document.getElementById('zoneLimitLabel');
  const zonesEl = document.getElementById('zones');
  const alertsEl = document.getElementById('alerts');
  const pendingBadge = document.getElementById('pendingBadge');
  const streamImg = document.getElementById('stream');
  const streamPlaceholder = document.getElementById('streamPlaceholder');
  const videoPanel = document.getElementById('videoPanel');
  const fullscreenBtn = document.getElementById('fullscreenBtn');
  const soundToggle = document.getElementById('soundToggle');
  const overlayButtons = document.querySelectorAll('[data-overlay]');

  const overlays = { heatmap: true, boxes: true, zones: true };
  let soundEnabled = false;
  let audioCtx = null;
  let highestSeenAlertId = null;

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
      if (document.fullscreenElement === videoPanel) {
        await document.exitFullscreen();
      } else if (videoPanel.requestFullscreen) {
        await videoPanel.requestFullscreen();
      }
    } catch (_) {
      // Fullscreen denied or unsupported.
    }
  });

  document.addEventListener('fullscreenchange', () => {
    const isFull = document.fullscreenElement === videoPanel;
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

  function renderZones(zones, zoneLimit) {
    const limit = Math.max(1, Number(zoneLimit) || 15);
    zoneLimitLabel.textContent = `Limit: ${limit}`;
    const entries = Object.entries(zones);
    if (entries.length === 0) {
      zonesEl.innerHTML = '<div class="empty">Waiting for pipeline data...</div>';
      return;
    }

    zonesEl.innerHTML = entries.map(([name, v]) => {
      const risk = escapeHtml(v.risk || 'low');
      const count = Number(v.count) || 0;
      const pct = Math.min(100, Math.round((count / limit) * 100));
      const cause = escapeHtml(v.cause || 'normal');
      const score = Number(v.score || 0).toFixed(2);
      return `
        <div class="zone-card ${risk}">
          <div class="zone-head">
            <span class="zone-name">Zone ${escapeHtml(name)}</span>
            <span class="risk-badge ${risk}">${risk}</span>
          </div>
          <div class="zone-count-row">
            <span class="zone-count">${formatCount(count)} <span class="muted">/ ${limit}</span></span>
            <span class="zone-score">Score ${score}</span>
          </div>
          <div class="limit-track" role="progressbar" aria-valuenow="${pct}" aria-valuemin="0" aria-valuemax="100">
            <div class="limit-fill ${risk}" style="width: ${pct}%"></div>
          </div>
          <div class="zone-cause">Cause: ${cause}</div>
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

  function renderAlerts(alerts) {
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
      const ts = new Date((a.ts || 0) * 1000).toLocaleTimeString([], { hour12: false });
      const confirmDisabled = a.status === 'confirmed' ? 'disabled' : '';
      const dismissDisabled = a.status === 'dismissed' ? 'disabled' : '';
      return `
        <div class="alert-item ${risk} ${resolvedClass}">
          <div class="alert-top">
            <div class="alert-tags">
              <span class="risk-badge ${risk}">${risk}</span>
              <span>Zone ${escapeHtml(a.zone)}</span>
              <span>&bull; ${escapeHtml(a.kind)}</span>
            </div>
            <div class="alert-tags">
              <span class="status-badge ${status}">${status}</span>
              <span class="alert-time">${ts}</span>
            </div>
          </div>
          <div class="alert-msg">${escapeHtml(a.message)}</div>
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
      a => (Number(a.id) || 0) > highestSeenAlertId && a.risk === 'high' && a.status === 'pending'
    );
    highestSeenAlertId = Math.max(highestSeenAlertId, maxId);
    if (hasNewHigh) playHighAlertChime();
  }

  async function tick() {
    try {
      const res = await fetch('/api/state');
      if (!res.ok) throw new Error(res.statusText);
      const s = await res.json();

      connDot.classList.remove('offline');
      connText.textContent = 'Live';

      const zones = s.zones || {};
      const alerts = s.alerts || [];
      const total = Object.values(zones).reduce((sum, z) => sum + (Number(z.count) || 0), 0);

      metricBackend.textContent = s.backend || '--';
      metricFps.textContent = Number(s.fps || 0).toFixed(1);
      metricInfer.textContent = `${Number(s.inference_ms || 0).toFixed(1)} ms`;
      metricTotal.textContent = formatCount(total);

      renderZones(zones, s.zone_limit);
      renderAlerts(alerts);
      checkHighAlertSound(alerts);
      pushChartSample(countChart, zones, 'count');
      pushChartSample(riskChart, zones, 'score');
    } catch (_) {
      connDot.classList.add('offline');
      connText.textContent = 'Reconnecting...';
    }
  }

  setInterval(tick, 1000);
  tick();
})();
