/* =====================================================
   YOLOv5 Web Detector — 핵심 탐지 로직
   TensorFlow.js + COCO-SSD (COCO 80-class 모델)
   ===================================================== */

'use strict';

// ─── 80개 COCO 클래스별 색상 팔레트 ───────────────────────────────
const CLASS_COLORS = {};
const PALETTE = [
  '#3b82f6','#ef4444','#22c55e','#f59e0b','#a855f7',
  '#06b6d4','#f97316','#ec4899','#10b981','#8b5cf6',
  '#14b8a6','#f43f5e','#84cc16','#0ea5e9','#d946ef',
  '#fb923c','#6366f1','#4ade80','#fbbf24','#c084fc'
];
const getColor = (cls) => {
  if (!CLASS_COLORS[cls]) {
    const idx = Object.keys(CLASS_COLORS).length % PALETTE.length;
    CLASS_COLORS[cls] = PALETTE[idx];
  }
  return CLASS_COLORS[cls];
};

// ─── DOM 참조 ────────────────────────────────────────────────────
const video        = document.getElementById('webcam');
const canvas       = document.getElementById('detectionCanvas');
const ctx          = canvas.getContext('2d');
const videoOverlay = document.getElementById('videoOverlay');
const overlayMsg   = document.getElementById('overlayMessage');
const scanLine     = document.getElementById('scanLine');
const modelBadge   = document.getElementById('modelBadge');
const fpsBadge     = document.getElementById('fpsBadge');

const startBtn      = document.getElementById('startBtn');
const stopBtn       = document.getElementById('stopBtn');
const screenshotBtn = document.getElementById('screenshotBtn');
const modelSelect   = document.getElementById('modelSelect');
const frameSkipSel  = document.getElementById('frameSkip');
const confSlider    = document.getElementById('confidenceSlider');
const confValue     = document.getElementById('confidenceValue');

const totalDetectedEl  = document.getElementById('totalDetected');
const framesProcessedEl= document.getElementById('framesProcessed');
const avgConfEl        = document.getElementById('avgConf');
const sessionTimeEl    = document.getElementById('sessionTime');
const detectionListEl  = document.getElementById('detectionList');
const countListEl      = document.getElementById('countList');
const logListEl        = document.getElementById('logList');
const clearLogBtn      = document.getElementById('clearLogBtn');

const screenshotModal  = document.getElementById('screenshotModal');
const closeModal       = document.getElementById('closeModal');
const screenshotImg    = document.getElementById('screenshotImg');
const downloadLink     = document.getElementById('downloadLink');

// ─── 상태 변수 ──────────────────────────────────────────────────
let model            = null;
let animFrameId      = null;
let isRunning        = false;
let frameCount       = 0;
let framesProcessed  = 0;
let totalDetected    = 0;
let totalConf        = 0;
let sessionStart     = null;
let sessionTimerId   = null;
let countMap         = {};   // { className: count }
let maxCount         = 0;

// ─── 유틸 ────────────────────────────────────────────────────────
function log(msg, type = 'info') {
  const li = document.createElement('li');
  li.className = `log-item log-${type}`;
  const now = new Date();
  const ts  = `${String(now.getHours()).padStart(2,'0')}:${String(now.getMinutes()).padStart(2,'0')}:${String(now.getSeconds()).padStart(2,'0')}`;
  li.textContent = `[${ts}] ${msg}`;
  logListEl.prepend(li);
  // 로그 50개 제한
  while (logListEl.children.length > 50) logListEl.lastElementChild.remove();
}

function hexToRgba(hex, alpha) {
  const r = parseInt(hex.slice(1,3),16);
  const g = parseInt(hex.slice(3,5),16);
  const b = parseInt(hex.slice(5,7),16);
  return `rgba(${r},${g},${b},${alpha})`;
}

// ─── 모델 로드 ───────────────────────────────────────────────────
async function loadModel() {
  log('TensorFlow.js 초기화 중...', 'info');
  overlayMsg.textContent = 'TensorFlow.js 초기화 중...';

  // warm-up (백엔드 초기화)
  await tf.ready();
  log(`TF 백엔드: ${tf.getBackend()}`, 'success');

  overlayMsg.textContent = 'COCO-SSD 모델 다운로드 중...';
  log('COCO-SSD 모델 로딩 중...', 'info');

  try {
    const base = modelSelect.value === 'coco-ssd-lite' ? 'lite_mobilenet_v2' : 'mobilenet_v2';
    model = await cocoSsd.load({ base });
    log('✅ 모델 로드 완료!', 'success');
    modelBadge.innerHTML = `<i class="fas fa-check-circle"></i> COCO-SSD (${base})`;
    overlayMsg.textContent = '카메라 권한을 요청 중...';
    await initCamera();
  } catch (err) {
    log(`❌ 모델 로드 실패: ${err.message}`, 'error');
    overlayMsg.textContent = `오류: ${err.message}`;
  }
}

// ─── 카메라 초기화 ────────────────────────────────────────────────
async function initCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'environment' },
      audio: false
    });
    video.srcObject = stream;
    video.onloadedmetadata = () => {
      canvas.width  = video.videoWidth;
      canvas.height = video.videoHeight;
      videoOverlay.classList.add('hidden');
      startBtn.disabled = false;
      screenshotBtn.disabled = false;
      log('📷 카메라 준비 완료!', 'success');
      log('탐지 시작 버튼을 눌러주세요.', 'info');
    };
  } catch (err) {
    let msg = '카메라를 사용할 수 없습니다.';
    if (err.name === 'NotAllowedError')  msg = '카메라 권한이 거부되었습니다. 브라우저 설정에서 허용해주세요.';
    if (err.name === 'NotFoundError')    msg = '카메라 장치를 찾을 수 없습니다.';
    if (err.name === 'NotReadableError') msg = '카메라가 다른 앱에서 사용 중입니다.';
    log(`❌ ${msg}`, 'error');
    overlayMsg.textContent = msg;
    videoOverlay.classList.remove('hidden');
  }
}

// ─── 탐지 루프 ───────────────────────────────────────────────────
async function detect() {
  if (!isRunning) return;

  frameCount++;
  const skip = parseInt(frameSkipSel.value, 10);

  if (frameCount % skip === 0 && model && video.readyState === 4) {
    const threshold = confSlider.value / 100;

    try {
      const t0 = performance.now();
      const predictions = await model.detect(video, 20, threshold);
      const dt = performance.now() - t0;

      framesProcessed++;
      framesProcessedEl.textContent = framesProcessed;

      // FPS 계산 (최근 처리 시간 기반)
      const fps = Math.round(1000 / dt);
      fpsBadge.innerHTML = `<i class="fas fa-tachometer-alt"></i> ${fps} FPS`;

      // 캔버스에 비디오 프레임 그리기
      canvas.width  = video.videoWidth;
      canvas.height = video.videoHeight;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      // 탐지 박스 렌더링
      renderDetections(predictions, threshold);

      // UI 업데이트
      updateStats(predictions);
      updateDetectionList(predictions, threshold);
    } catch (err) {
      log(`탐지 오류: ${err.message}`, 'warn');
    }
  }

  animFrameId = requestAnimationFrame(detect);
}

// ─── 바운딩 박스 렌더링 ──────────────────────────────────────────
function renderDetections(predictions, threshold) {
  const W = canvas.width;
  const H = canvas.height;
  const scale = Math.min(W, H) / 640;

  predictions.forEach(pred => {
    const [x, y, w, h] = pred.bbox;
    const score  = pred.score;
    const label  = pred.class;
    const color  = getColor(label);
    const pct    = Math.round(score * 100);

    // 박스 그리기
    ctx.strokeStyle = color;
    ctx.lineWidth   = Math.max(2, 2 * scale);
    ctx.strokeRect(x, y, w, h);

    // 박스 내부 반투명 fill
    ctx.fillStyle = hexToRgba(color, 0.08);
    ctx.fillRect(x, y, w, h);

    // 코너 강조
    const cs = Math.min(20, w * 0.2, h * 0.2);
    ctx.strokeStyle = color;
    ctx.lineWidth   = Math.max(3, 3 * scale);
    // TL
    ctx.beginPath(); ctx.moveTo(x, y + cs); ctx.lineTo(x, y); ctx.lineTo(x + cs, y); ctx.stroke();
    // TR
    ctx.beginPath(); ctx.moveTo(x+w-cs, y); ctx.lineTo(x+w, y); ctx.lineTo(x+w, y+cs); ctx.stroke();
    // BL
    ctx.beginPath(); ctx.moveTo(x, y+h-cs); ctx.lineTo(x, y+h); ctx.lineTo(x+cs, y+h); ctx.stroke();
    // BR
    ctx.beginPath(); ctx.moveTo(x+w-cs, y+h); ctx.lineTo(x+w, y+h); ctx.lineTo(x+w, y+h-cs); ctx.stroke();

    // 라벨 배경 + 텍스트
    const fontSize = Math.max(11, 12 * scale);
    ctx.font       = `700 ${fontSize}px Inter, sans-serif`;
    const text     = `${label} ${pct}%`;
    const tw       = ctx.measureText(text).width;
    const th       = fontSize + 6;
    const lx       = x;
    const ly       = y > th + 2 ? y - th - 2 : y + 2;

    ctx.fillStyle   = color;
    roundRect(ctx, lx, ly, tw + 10, th, 4);
    ctx.fill();

    ctx.fillStyle = '#fff';
    ctx.fillText(text, lx + 5, ly + fontSize);
  });
}

// 둥근 사각형 헬퍼
function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

// ─── 통계 업데이트 ────────────────────────────────────────────────
function updateStats(predictions) {
  if (predictions.length > 0) {
    totalDetected += predictions.length;
    totalConf += predictions.reduce((s, p) => s + p.score, 0);
    totalDetectedEl.textContent  = totalDetected;
    avgConfEl.textContent        = `${Math.round((totalConf / framesProcessed) * 100)}%`;

    // 누적 카운트
    predictions.forEach(p => {
      countMap[p.class] = (countMap[p.class] || 0) + 1;
      if (countMap[p.class] > maxCount) maxCount = countMap[p.class];
    });
    renderCountList();
  }
}

function renderCountList() {
  const sorted = Object.entries(countMap).sort((a,b) => b[1] - a[1]).slice(0, 15);
  if (sorted.length === 0) {
    countListEl.innerHTML = '<p class="empty-msg">탐지를 시작하면 집계됩니다</p>';
    return;
  }
  const max = sorted[0][1];
  countListEl.innerHTML = sorted.map(([cls, cnt]) => {
    const color = getColor(cls);
    const pct   = Math.round((cnt / max) * 100);
    return `
      <div class="count-item">
        <span class="count-name" title="${cls}">${cls}</span>
        <div class="count-bar-wrap">
          <div class="count-bar" style="width:${pct}%;background:linear-gradient(90deg,${color},${color}88)"></div>
        </div>
        <span class="count-num">${cnt}</span>
      </div>`;
  }).join('');
}

// ─── 현재 탐지 리스트 ─────────────────────────────────────────────
let prevLabels = [];
function updateDetectionList(predictions, threshold) {
  if (predictions.length === 0) {
    detectionListEl.innerHTML = '<li class="detection-empty">탐지된 객체가 없습니다</li>';
    return;
  }

  const items = predictions.map(p => {
    const pct   = Math.round(p.score * 100);
    const color = getColor(p.class);
    const confClass = pct >= 75 ? 'conf-high' : pct >= 50 ? 'conf-medium' : 'conf-low';
    return `
      <li class="detection-item" style="border-left-color:${color}">
        <span class="detection-label">${p.class}</span>
        <span class="detection-conf ${confClass}">${pct}%</span>
      </li>`;
  }).join('');
  detectionListEl.innerHTML = items;

  // 새로 등장한 라벨만 로그
  const labels = predictions.map(p => p.class);
  const newItems = labels.filter(l => !prevLabels.includes(l));
  if (newItems.length) log(`🎯 탐지: ${newItems.join(', ')}`, 'detect');
  prevLabels = labels;
}

// ─── 세션 타이머 ─────────────────────────────────────────────────
function startTimer() {
  sessionStart  = Date.now();
  sessionTimerId = setInterval(() => {
    const elapsed = Math.floor((Date.now() - sessionStart) / 1000);
    const m = String(Math.floor(elapsed / 60)).padStart(2,'0');
    const s = String(elapsed % 60).padStart(2,'0');
    sessionTimeEl.textContent = `${m}:${s}`;
  }, 1000);
}
function stopTimer() {
  clearInterval(sessionTimerId);
}

// ─── 시작 / 정지 ─────────────────────────────────────────────────
startBtn.addEventListener('click', () => {
  if (isRunning) return;
  isRunning = true;
  frameCount = 0;
  startBtn.disabled = true;
  stopBtn.disabled  = false;
  scanLine.classList.add('active');
  startTimer();
  log('▶ 탐지 시작됨', 'success');
  detect();
});

stopBtn.addEventListener('click', () => {
  isRunning = false;
  cancelAnimationFrame(animFrameId);
  stopTimer();
  startBtn.disabled = false;
  stopBtn.disabled  = true;
  scanLine.classList.remove('active');
  log('⏹ 탐지 정지됨', 'warn');
  // 마지막 프레임 유지 (비디오 캔버스에 정지 표시)
  ctx.fillStyle = 'rgba(0,0,0,0.4)';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = '#fff';
  ctx.font = 'bold 24px Inter';
  ctx.textAlign = 'center';
  ctx.fillText('⏹ 탐지 정지', canvas.width/2, canvas.height/2);
  ctx.textAlign = 'left';
});

// ─── 스크린샷 ────────────────────────────────────────────────────
screenshotBtn.addEventListener('click', () => {
  if (canvas.width === 0) return;
  // 현재 캔버스 스냅샷
  const snap = document.createElement('canvas');
  snap.width  = canvas.width;
  snap.height = canvas.height;
  const sc = snap.getContext('2d');
  sc.drawImage(video, 0, 0);
  sc.drawImage(canvas, 0, 0); // 탐지 결과 오버레이

  const dataUrl = snap.toDataURL('image/png');
  screenshotImg.src    = dataUrl;
  downloadLink.href    = dataUrl;
  downloadLink.download = `yolo_${Date.now()}.png`;
  screenshotModal.classList.add('open');
  log('📸 스크린샷 캡처 완료', 'success');
});
closeModal.addEventListener('click', () => screenshotModal.classList.remove('open'));
screenshotModal.addEventListener('click', e => {
  if (e.target === screenshotModal) screenshotModal.classList.remove('open');
});

// ─── 신뢰도 슬라이더 ─────────────────────────────────────────────
confSlider.addEventListener('input', () => {
  confValue.textContent = `${confSlider.value}%`;
});

// ─── 로그 지우기 ─────────────────────────────────────────────────
clearLogBtn.addEventListener('click', () => {
  logListEl.innerHTML = '<li class="log-item log-info">[시스템] 로그가 지워졌습니다.</li>';
});

// ─── 모델 변경 ───────────────────────────────────────────────────
modelSelect.addEventListener('change', async () => {
  if (isRunning) {
    stopBtn.click(); // 실행 중이면 먼저 정지
  }
  model = null;
  startBtn.disabled = true;
  videoOverlay.classList.remove('hidden');
  modelBadge.innerHTML = '<i class="fas fa-circle-notch fa-spin"></i> 모델 교체 중...';
  overlayMsg.textContent = '새 모델을 로딩 중...';
  log(`모델 전환 중: ${modelSelect.value}`, 'info');
  try {
    const base = modelSelect.value === 'coco-ssd-lite' ? 'lite_mobilenet_v2' : 'mobilenet_v2';
    model = await cocoSsd.load({ base });
    modelBadge.innerHTML = `<i class="fas fa-check-circle"></i> COCO-SSD (${base})`;
    videoOverlay.classList.add('hidden');
    startBtn.disabled = false;
    log(`✅ 모델 전환 완료: ${base}`, 'success');
  } catch (err) {
    log(`❌ 모델 로드 실패: ${err.message}`, 'error');
  }
});

// ─── 초기 실행 ───────────────────────────────────────────────────
window.addEventListener('DOMContentLoaded', () => {
  log('YOLOv5 Web Detector v1.0 시작', 'info');
  log('TensorFlow.js + COCO-SSD 로딩 중...', 'info');
  loadModel();
});
