const $ = id => document.getElementById(id);
let source = 'sample', job = null, tick = null, hadPreview = false, restoring = false;
document.querySelectorAll('.source').forEach(button => button.addEventListener('click', () => {
  source = button.dataset.source;
  document.querySelectorAll('.source').forEach(el => el.classList.toggle('selected', el === button));
  $('uploadBox').hidden = source !== 'upload';
}));
$('file').addEventListener('change', e => $('filename').textContent = e.target.files[0]?.name || 'Chưa chọn tệp');
$('duration').addEventListener('input', e => $('durationValue').textContent = `${e.target.value} giây`);
$('fullVideo').addEventListener('change', e => $('duration').disabled = e.target.checked);
function message(text) { $('progressText').textContent = text; }
function setBusy(busy) { $('start').disabled = busy; $('start').firstChild.textContent = busy ? 'Đang phân tích ' : 'Bắt đầu phân tích '; }
function display(data) {
  if (restoring) {
    source = data.label.includes('ACCIDENT') ? 'accident' : data.label.includes('Video mẫu') ? 'sample' : 'upload';
    document.querySelectorAll('.source').forEach(el => el.classList.toggle('selected', el.dataset.source === source));
    $('uploadBox').hidden = source !== 'upload';
    restoring = false;
  }
  const active = ['loading','processing'].includes(data.status);
  $('statePill').textContent = ({loading:'ĐANG TẢI',processing:'ĐANG XỬ LÝ',done:'HOÀN THÀNH',error:'CÓ LỖI'})[data.status] || 'CHỜ VIDEO';
  $('vehicleCount').textContent = data.vehicles ?? 0;
  $('eventCount').textContent = data.events.length + (data.model_events?.length || 0);
  $('mode').textContent = data.mode || 'YOLO26s + ByteTrack';
  $('screenLabel').textContent = (data.mode || 'YOLO26S + BYTETRACK').toUpperCase();
  const percent = data.total ? Math.min(100, Math.round(100 * data.current / data.total)) : 0;
  $('percent').textContent = `${percent}%`;
  $('bar').style.width = `${percent}%`;
  $('progressCount').textContent = `${data.current} / ${data.total || '…'} khung`;
  message(data.message ? `${data.label} · ${data.message}` : `${data.label} · ${data.current} khung đã phân tích`);
  if (active && data.current && data.current > 0) {
    $('placeholder').hidden = true;
    $('preview').hidden = false;
    $('screenLabel').hidden = false;
    $('preview').src = `/api/jobs/${job}/preview?t=${Date.now()}`;
    hadPreview = true;
  }
  const list = $('events'); list.replaceChildren();
  const flagged = [...data.events.map(event => ({...event, kind:'rule'})),
                   ...(data.model_events || []).map(event => ({...event, kind:'model'}))]
    .sort((a,b) => a.time_s - b.time_s);
  if (!flagged.length) {
    const empty = document.createElement('div'); empty.className = 'events-empty';
    empty.textContent = 'Chưa có tình huống nào cần xem lại. Điều này không chứng minh video không có tai nạn.';
    list.append(empty);
  } else flagged.slice(-8).reverse().forEach(event => {
    const item = document.createElement('div'); item.className = 'event';
    item.tabIndex = 0; item.title = 'Nhấn để xem đoạn video gần thời điểm này';
    const review = () => {
      const video = $('playback');
      if (video.currentSrc) video.currentTime = Math.max(0, event.time_s - 0.6);
      document.querySelector('.screen-panel').scrollIntoView({block:'start', behavior:'smooth'});
    };
    item.addEventListener('click', review);
    item.addEventListener('keydown', e => { if (e.key === 'Enter') review(); });
    const text = document.createElement('div'); const title = document.createElement('b');
    title.textContent = event.kind === 'model'
      ? `MÔ HÌNH R(2+1)D-18 GẮN CỜ · CẦN KIỂM TRA`
      : `ỨNG VIÊN BAN ĐẦU · ${(event.pair_label || `XE #${event.vehicle_a} ↔ XE #${event.vehicle_b}`).toUpperCase()}`;
    const detail = document.createElement('small');
    detail.textContent = event.kind === 'model'
      ? `Xác suất 3D CNN: ${(event.probability * 100).toFixed(1)}%${event.calibrated_confidence_pct ? ` · Độ tự tin hiệu chuẩn: ${event.calibrated_confidence_pct}%` : ''}`
      : `${event.reason} · khoảng cách: ${event.foot_gap_in_vehicle_heights}× chiều cao xe${event.yolo_conf_pct ? ` · YOLO ${event.yolo_conf_pct}%` : ''}`;
    const time = document.createElement('time'); time.textContent = `${event.time_s}s`;
    text.append(title, detail);
    if (event.clip_file && data.status === 'done') {
      const clipLink = document.createElement('a');
      clipLink.href = `/api/jobs/${job}/files/${event.clip_file}`;
      clipLink.target = '_blank';
      clipLink.rel = 'noopener';
      clipLink.textContent = ' ↗ Clip 5s';
      clipLink.addEventListener('click', e => e.stopPropagation());
      detail.append(clipLink);
    }
    item.append(text, time); list.append(item);
  });
  if (!active) {
    clearInterval(tick); tick = null; setBusy(false);
    if (data.status === 'done') {
      $('placeholder').hidden = true;
      $('downloads').hidden = false;
      $('videoLink').href = `/api/jobs/${job}/files/${data.video || data.raw_video}`;
      $('videoLink').textContent = data.video ? '↗ Video đã chú thích' : '↓ Video gốc MP4V (cần VLC)';
      $('tracksLink').href = `/api/jobs/${job}/files/trajectories.csv`;
      $('eventsLink').href = `/api/jobs/${job}/files/candidates.csv`;
      $('modelLink').href = `/api/jobs/${job}/files/model_events.csv`;
      if (data.video) {
        $('preview').hidden = true;
        $('playback').src = $('videoLink').href;
        $('playback').hidden = false;
        $('playback').load();
      }
      if (data.verdict || data.analytics?.verdict) renderVerdict(data.verdict || data.analytics.verdict);
      if (data.analytics) renderAnalytics(data.analytics);
      const rep = data.incident_report || data.analytics?.incident_report;
      if (rep) renderReport(rep);
    }
  }
}
function renderReport(r) {
  const panel = $('reportPanel');
  panel.hidden = false;
  $('reportTitle').textContent = `Biên bản hiện trường ${r.report_id || ''} · t=${r.impact_time_s}s`;
  const cb = r.confidence_breakdown || {};
  $('reportTier').textContent = typeof cb.calibrated_conf_pct === 'number'
    ? `TIN CẬY: ${cb.confidence_tier || '—'} (${cb.calibrated_conf_pct}%)`
    : 'ĐIỂM CHƯA HIỆU CHUẨN';
  $('reportVehicles').textContent = r.involved_vehicles || '—';
  $('reportMech').textContent = r.collision_type || '—';
  const visual = typeof cb.stage2_conf_pct === 'number' ? `${cb.stage2_conf_pct}%` : '—';
  $('reportConf3').textContent = `YOLO ${cb.yolo_conf_pct ?? 0}% · Động học ${cb.kinematic_conf_pct ?? 0}% · 3D CNN ${visual}`;
  $('reportNarrative').textContent = r.vietnamese_narrative || '';
  const sb = $('reportStoryboard');
  if (r.storyboard_file && job) {
    sb.src = `/api/jobs/${job}/files/${r.storyboard_file}?t=${Date.now()}`;
    sb.hidden = false;
  } else {
    sb.hidden = true;
  }
  if (job) {
    $('reportMdLink').href = `/api/jobs/${job}/files/incident_report.md`;
    $('reportJsonLink').href = `/api/jobs/${job}/files/incident_report.json`;
  }
  $('feedbackStatus').textContent = '';
}
document.querySelectorAll('.fb-btn').forEach(btn => btn.addEventListener('click', async () => {
  if (!job) return;
  try {
    const res = await fetch(`/api/jobs/${job}/feedback`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({label: btn.dataset.fb}),
    });
    const d = await res.json();
    $('feedbackStatus').textContent = d.ok
      ? `Đã lưu mẫu #${d.saved_count} (${d.parquet_saved ? 'Parquet + JSONL' : 'CSV + JSONL'})`
      : (d.error || 'Lỗi lưu phản hồi');
  } catch (e) {
    $('feedbackStatus').textContent = 'Không gửi được phản hồi';
  }
}));
function renderVerdict(v) {
  const box = $('verdictBanner');
  const normal = v.code === 'NORMAL_TRAFFIC';
  const accident = v.code === 'ACCIDENT_DETECTED';
  box.hidden = false;
  box.className = 'verdict ' + (accident ? 'accident' : normal ? 'normal' : 'suspect');
  $('verdictBadge').textContent = accident ? 'TAI NẠN' : normal ? 'KHÔNG PHÁT HIỆN' : 'CẦN XÁC MINH';
  $('verdictTitle').textContent = v.label || '—';
  $('verdictSummary').textContent = v.summary || '';
  $('verdictConf').textContent = typeof v.confidence_pct === 'number' ? `Điểm 3D CNN: ${v.confidence_pct}%` : '—';
  const jump = $('verdictJump');
  if (typeof v.impact_time_s === 'number') {
    jump.hidden = false;
    jump.textContent = `▶ Xem tại ${v.impact_time_s}s`;
    jump.onclick = () => {
      const video = $('playback');
      if (video.currentSrc) {
        video.currentTime = Math.max(0, v.impact_time_s - 0.6);
        video.play().catch(() => {});
      }
    };
  } else {
    jump.hidden = true;
  }
  const clip = $('verdictClip');
  if (v.clip_file && job) {
    clip.hidden = false;
    clip.href = `/api/jobs/${job}/files/${v.clip_file}`;
  } else {
    clip.hidden = true;
  }
}
function drawSeriesCanvas(canvas, points, opts) {
  const dpr = window.devicePixelRatio || 1;
  const cssW = Math.max(320, canvas.clientWidth || 720);
  const cssH = canvas.height || 120;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const pad = {l: 42, r: 16, t: 12, b: 22};
  const pw = cssW - pad.l - pad.r, ph = cssH - pad.t - pad.b;
  const maxT = Math.max(1, opts.duration || 1);
  const maxY = Math.max(opts.minMaxY || 0.1, ...points.map(p => p.y));
  ctx.fillStyle = '#0b151c';
  ctx.fillRect(0, 0, cssW, cssH);
  // Shaded event intervals (Russian notebook axvspan style)
  (opts.windows || []).forEach(w => {
    const x1 = pad.l + (w.start_s / maxT) * pw;
    const x2 = pad.l + (Math.min(maxT, w.end_s) / maxT) * pw;
    ctx.fillStyle = w.kind === 'model' ? 'rgba(244, 63, 94, 0.22)' : 'rgba(243, 183, 101, 0.16)';
    ctx.fillRect(x1, pad.t, Math.max(4, x2 - x1), ph);
  });
  // Grid & Y ticks
  ctx.strokeStyle = '#1d323b'; ctx.lineWidth = 1;
  ctx.fillStyle = '#7e99a3'; ctx.font = '10px IBM Plex Mono, monospace';
  for (let i = 0; i <= 3; i++) {
    const y = pad.t + (ph * i) / 3;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(cssW - pad.r, y); ctx.stroke();
    const val = (maxY * (3 - i)) / 3;
    ctx.fillText(val.toFixed(2), 4, y + 3);
  }
  // X ticks (seconds)
  const stepS = maxT <= 10 ? 2 : maxT <= 25 ? 5 : 10;
  for (let s = 0; s <= maxT; s += stepS) {
    const x = pad.l + (s / maxT) * pw;
    ctx.fillText(`${s}s`, x - 6, cssH - 6);
  }
  // Optional threshold line
  if (typeof opts.threshold === 'number' && opts.threshold <= maxY) {
    const ty = pad.t + ph * (1 - opts.threshold / maxY);
    ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = '#fb7185'; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(pad.l, ty); ctx.lineTo(cssW - pad.r, ty); ctx.stroke();
    ctx.fillStyle = '#fb7185'; ctx.fillText(`tau*=${opts.threshold.toFixed(2)}`, cssW - pad.r - 62, Math.max(pad.t + 10, ty - 4));
    ctx.restore();
  }
  if (!points.length) {
    ctx.fillStyle = '#6f888d'; ctx.fillText('Không có dữ liệu chuỗi thời gian cho mục này', pad.l + 12, pad.t + ph / 2);
    return;
  }
  // Connect points within small gaps + scatter dots
  ctx.strokeStyle = opts.color; ctx.lineWidth = 1.6;
  ctx.beginPath();
  points.forEach((p, i) => {
    const x = pad.l + (p.x / maxT) * pw;
    const y = pad.t + ph * (1 - Math.min(maxY, Math.max(0, p.y)) / maxY);
    if (i === 0 || (p.x - points[i - 1].x) > 0.6) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.fillStyle = opts.color;
  points.forEach(p => {
    const x = pad.l + (p.x / maxT) * pw;
    const y = pad.t + ph * (1 - Math.min(maxY, Math.max(0, p.y)) / maxY);
    ctx.beginPath(); ctx.arc(x, y, 2.5, 0, Math.PI * 2); ctx.fill();
  });
  canvas.onclick = e => {
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left - pad.l) / pw));
    const video = $('playback');
    if (video.currentSrc) {
      video.currentTime = ratio * maxT;
      document.querySelector('.screen-panel').scrollIntoView({block:'start', behavior:'smooth'});
    }
  };
}
function renderAnalytics(a) {
  const panel = $('chartsPanel');
  panel.hidden = false;
  const dur = a.duration_s || 20;
  const wins = a.event_windows || [];
  const ps = a.pair_series;
  $('chartsTitle').textContent = ps
    ? `Tương tác cặp XE #${ps.vehicle_a} ↔ XE #${ps.vehicle_b} & ${a.stage2 || 'R(2+1)D-18'}`
    : `Biểu đồ độ tự tin ${a.stage2 || 'R(2+1)D-18'} theo thời gian`;
  const distPts = ps ? ps.points.map(p => ({x: p.time_s, y: p.center_distance})) : [];
  const iouPts = ps ? ps.points.map(p => ({x: p.time_s, y: p.iou})) : [];
  const pairScores = a.pair_model_timeline || [];
  const probPts = (pairScores.length ? pairScores : a.model_timeline || []).map(p => ({x: p.time_s, y: p.prob}));
  $('distLegend').textContent = distPts.length ? `min=${Math.min(...distPts.map(p => p.y)).toFixed(3)}` : 'Chưa có cặp xe';
  $('iouLegend').textContent = iouPts.length ? `max=${Math.max(...iouPts.map(p => p.y)).toFixed(3)}` : 'Chưa có cặp xe';
  $('probLegend').textContent = probPts.length
    ? `${pairScores.length ? 'Cặp xe' : 'Toàn cảnh'} · max=${(probPts.reduce((peak, p) => Math.max(peak, p.y), 0) * 100).toFixed(1)}% · ngưỡng gốc=${((a.threshold || 0.5) * 100).toFixed(1)}%`
    : 'Chưa có điểm mô hình';
  requestAnimationFrame(() => {
    drawSeriesCanvas($('distChart'), distPts, {duration: dur, windows: wins, color: '#38bdf8', minMaxY: 0.25});
    drawSeriesCanvas($('iouChart'), iouPts, {duration: dur, windows: wins, color: '#f59e0b', minMaxY: 0.2});
    drawSeriesCanvas($('probChart'), probPts, {duration: dur, windows: wins, color: '#66e3c4', minMaxY: 1.0, threshold: a.threshold});
  });
}
async function refresh() {
  if (!job) return;
  try {
    const response = await fetch(`/api/jobs/${job}`, {cache:'no-store'});
    if (!response.ok) throw Error('Không thể cập nhật trạng thái');
    display(await response.json());
  } catch(err) { message(err.message); }
}
$('start').addEventListener('click', async () => {
  if (source === 'upload' && !$('file').files.length) { message('Chọn một video trước khi chạy.'); return; }
  setBusy(true); $('downloads').hidden = true; $('chartsPanel').hidden = true; $('verdictBanner').hidden = true; $('reportPanel').hidden = true; $('playback').hidden = true; $('playback').removeAttribute('src');
  $('preview').hidden = true; $('placeholder').hidden = false; hadPreview = false;
  message('Đang chuẩn bị...');
  const body = new FormData();
  body.set('source', source);
  body.set('duration', $('fullVideo').checked ? 'full' : $('duration').value);
  body.set('verifier_window', $('verifierWindow').value);
  if (source === 'upload') body.set('file', $('file').files[0]);
  try {
    const response = await fetch('/api/start', {method:'POST', body});
    const data = await response.json();
    if (!response.ok) throw Error(data.error || 'Không thể chạy');
    job = data.id; await refresh();
    tick = setInterval(refresh, 850);
  } catch (error) { message(error.message); setBusy(false); }
});
fetch('/api/latest').then(r => r.json()).then(data => {
  if (job || !data.id) return;
  job = data.id;
  restoring = true;
  refresh().then(() => { if (tick === null && $('statePill').textContent.includes('ĐANG')) tick = setInterval(refresh, 850); });
}).catch(() => {});
