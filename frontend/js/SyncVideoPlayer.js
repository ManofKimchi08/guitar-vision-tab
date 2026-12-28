const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],
  [0,5],[5,6],[6,7],[7,8],
  [5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],
  [13,17],[17,18],[18,19],[19,20],[0,17],
];

export class SyncVideoPlayer {
  constructor(root, callbacks) {
    this.root = root;
    this.callbacks = callbacks;
    this.overlays = [];
    this.showOverlay = true;
    this.calibrating = false;
    this.calibPoints = [];
    this.manualQuad = null;
    this._rafId = null;

    this.root.innerHTML = `
      <div class="pane-header">
        <div class="pane-title">
          <span>실제 연주 동영상</span>
          <span id="video-vis-badge" class="badge badge-ok hidden"></span>
        </div>
        <div class="input-group">
          <button class="btn btn-xs btn-sky-soft" id="btn-toggle-overlay">AI 오버레이 ON</button>
          <button class="btn btn-xs" id="btn-calibrate-4pt">4점 보정</button>
          <button class="btn btn-xs" id="btn-show-diag" title="사전 진단 리포트 보기">진단</button>
        </div>
      </div>

      <div class="video-stage" id="video-stage">
        <video id="main-video" playsinline></video>
        <canvas id="vision-canvas"></canvas>
      </div>

      <div id="calib-guide" class="warn-item hidden" style="margin:0;padding:8px 10px;font-size:12px;">
        <strong>지판 4점 수동 보정:</strong> ① 너트 6번줄(위) → ② 12프렛 6번줄(위) → ③ 12프렛 1번줄(아래) → ④ 너트 1번줄(아래) 순으로 4점을 클릭하세요.
        <div style="margin-top:6px;display:flex;gap:6px;">
          <button class="btn btn-xs" id="btn-calib-reset">초기화</button>
          <button class="btn btn-xs" id="btn-calib-cancel">취소</button>
          <button class="btn btn-xs btn-primary hidden" id="btn-calib-apply">좌표 적용 재분석</button>
        </div>
      </div>

      <div class="video-footer">
        <span id="overlay-live-info">프레임 대기 중</span>
        <label class="vol-label">
          원음 볼륨
          <input type="range" id="rng-vid-vol" min="0" max="1" step="0.05" value="1" />
        </label>
      </div>
    `;

    this.video = this.root.querySelector("#main-video");
    this.canvas = this.root.querySelector("#vision-canvas");
    this.stage = this.root.querySelector("#video-stage");
    this.ctx = this.canvas.getContext("2d");

    this._bindEvents();
  }

  _bindEvents() {
    const overlayBtn = this.root.querySelector("#btn-toggle-overlay");
    overlayBtn.addEventListener("click", () => {
      this.showOverlay = !this.showOverlay;
      overlayBtn.textContent = this.showOverlay ? "AI 오버레이 ON" : "AI 오버레이 OFF";
      overlayBtn.className = this.showOverlay ? "btn btn-xs btn-sky-soft" : "btn btn-xs";
      this._drawOverlayAt(this.video.currentTime);
    });

    this.root.querySelector("#btn-calibrate-4pt").addEventListener("click", () => {
      if (this.calibrating) this.exitCalibrationMode();
      else this.enterCalibrationMode();
    });

    this.root.querySelector("#btn-show-diag").addEventListener("click", () => {
      this.callbacks.onOpenDiagnostic?.();
    });

    this.root.querySelector("#btn-calib-reset").addEventListener("click", () => {
      this.calibPoints = [];
      this.root.querySelector("#btn-calib-apply").classList.add("hidden");
      this._drawCalibrationPoints();
    });

    this.root.querySelector("#btn-calib-cancel").addEventListener("click", () => {
      this.exitCalibrationMode();
    });

    this.root.querySelector("#btn-calib-apply").addEventListener("click", () => {
      if (this.calibPoints.length === 4) {
        this.manualQuad = this.calibPoints.slice();
        this.exitCalibrationMode();
        this.callbacks.onApplyManualQuad?.(this.manualQuad);
      }
    });

    this.root.querySelector("#rng-vid-vol").addEventListener("input", (e) => {
      this.setVolume(parseFloat(e.target.value));
    });

    // Clicking video viewport toggles play/pause when not calibrating
    this.stage.addEventListener("click", (e) => {
      if (this.calibrating) return;
      if (e.target === this.video || e.target === this.stage) {
        this.togglePlay();
      }
    });

    this.canvas.addEventListener("click", (e) => {
      if (!this.calibrating) return;
      const rect = this.canvas.getBoundingClientRect();
      const vw = this.video.videoWidth || 960;
      const vh = this.video.videoHeight || 540;
      const x = ((e.clientX - rect.left) / rect.width) * vw;
      const y = ((e.clientY - rect.top) / rect.height) * vh;
      if (this.calibPoints.length < 4) {
        this.calibPoints.push([Math.round(x), Math.round(y)]);
      }
      if (this.calibPoints.length === 4) {
        this.root.querySelector("#btn-calib-apply").classList.remove("hidden");
      }
      this._drawCalibrationPoints();
    });

    const syncTick = () => {
      this._drawOverlayAt(this.video.currentTime);
      this.callbacks.onTimeUpdate?.(this.video.currentTime, !this.video.paused);
      if (!this.video.paused && !this.video.ended) {
        this._rafId = requestAnimationFrame(syncTick);
      } else {
        this._rafId = null;
      }
    };

    this.video.addEventListener("play", () => {
      if (!this._rafId) this._rafId = requestAnimationFrame(syncTick);
      this.callbacks.onPlayState?.(true);
    });
    this.video.addEventListener("pause", () => {
      if (this._rafId) cancelAnimationFrame(this._rafId);
      this._rafId = null;
      this.callbacks.onPlayState?.(false);
    });
    this.video.addEventListener("ended", () => {
      if (this._rafId) cancelAnimationFrame(this._rafId);
      this._rafId = null;
      this.callbacks.onPlayState?.(false);
    });
    this.video.addEventListener("seeked", () => {
      this._drawOverlayAt(this.video.currentTime);
      this.callbacks.onTimeUpdate?.(this.video.currentTime, !this.video.paused);
    });
    this.video.addEventListener("loadedmetadata", () => {
      this.canvas.width = this.video.videoWidth || 960;
      this.canvas.height = this.video.videoHeight || 540;
      this._drawOverlayAt(0);
      this.callbacks.onDurationReady?.(this.video.duration || 0);
    });
  }

  loadSession(sessionId, overlays = [], preflight = null) {
    this.overlays = overlays;
    this.video.src = `/api/media/${sessionId}/video?t=${Date.now()}`;
    const badge = this.root.querySelector("#video-vis-badge");
    if (preflight) {
      badge.classList.remove("hidden");
      if (preflight.has_warnings) {
        badge.className = "badge badge-warn";
        badge.textContent = "부분/유추 포함";
      } else {
        badge.className = "badge badge-ok";
        badge.textContent = "양손·지판 선명";
      }
    }
  }

  togglePlay() {
    if (this.video.paused || this.video.ended) {
      this.play();
    } else {
      this.pause();
    }
  }

  play() {
    return this.video.play().catch(() => {});
  }

  pause() {
    this.video.pause();
  }

  isPaused() {
    return this.video.paused || this.video.ended;
  }

  getCurrentTime() {
    return this.video.currentTime || 0;
  }

  getDuration() {
    return Number.isFinite(this.video.duration) ? this.video.duration : 0;
  }

  setPlaybackRate(rate) {
    this.video.playbackRate = rate;
  }

  setVolume(vol) {
    this.video.volume = Math.max(0, Math.min(1, vol));
  }

  seekTo(sec, autoplay = false) {
    this.video.currentTime = Math.max(0, sec);
    this._drawOverlayAt(this.video.currentTime);
    if (autoplay) this.play();
  }

  enterCalibrationMode() {
    this.calibrating = true;
    this.calibPoints = [];
    this.video.pause();
    this.stage.classList.add("calibrating");
    this.root.querySelector("#calib-guide").classList.remove("hidden");
    this.root.querySelector("#btn-calib-apply").classList.add("hidden");
    this._drawCalibrationPoints();
  }

  exitCalibrationMode() {
    this.calibrating = false;
    this.stage.classList.remove("calibrating");
    this.root.querySelector("#calib-guide").classList.add("hidden");
    this._drawOverlayAt(this.video.currentTime);
  }

  _drawCalibrationPoints() {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    this.calibPoints.forEach(([x, y], idx) => {
      ctx.fillStyle = "#f59e0b";
      ctx.beginPath();
      ctx.arc(x, y, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#fff";
      ctx.font = "bold 14px sans-serif";
      ctx.fillText(String(idx + 1), x + 10, y - 6);
    });
    if (this.calibPoints.length >= 2) {
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(this.calibPoints[0][0], this.calibPoints[0][1]);
      for (let i = 1; i < this.calibPoints.length; i++) {
        ctx.lineTo(this.calibPoints[i][0], this.calibPoints[i][1]);
      }
      if (this.calibPoints.length === 4) ctx.closePath();
      ctx.stroke();
    }
  }

  _drawOverlayAt(tSec) {
    if (this.calibrating) return;
    const ctx = this.ctx;
    const w = this.canvas.width;
    const h = this.canvas.height;
    ctx.clearRect(0, 0, w, h);
    if (!this.showOverlay || !this.overlays.length) return;

    let best = this.overlays[0];
    let bestDiff = Math.abs(best.time_sec - tSec);
    for (let i = 1; i < this.overlays.length; i++) {
      const d = Math.abs(this.overlays[i].time_sec - tSec);
      if (d < bestDiff) {
        best = this.overlays[i];
        bestDiff = d;
      }
    }

    const s = Math.max(0.75, Math.min(3.2, w / 640));
    const fretLines = best.fret_lines || [];
    const fretOffset = Math.round(best.fret_offset || 0);

    ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
    ctx.lineWidth = 1.1 * s;
    for (const seg of best.string_lines || []) {
      ctx.beginPath();
      ctx.moveTo(seg[0][0], seg[0][1]);
      ctx.lineTo(seg[1][0], seg[1][1]);
      ctx.stroke();
    }

    for (let i = 0; i < fretLines.length; i++) {
      const seg = fretLines[i];
      const fNum = i + fretOffset;
      const isNut = i === 0 && fretOffset === 0;
      const isMult3 = fNum > 0 && fNum % 3 === 0;
      ctx.strokeStyle = isNut
        ? "rgba(248, 250, 252, 0.85)"
        : isMult3
        ? "rgba(56, 189, 248, 0.82)"
        : "rgba(56, 189, 248, 0.42)";
      ctx.lineWidth = (isNut ? 2.0 : isMult3 ? 1.6 : 1.1) * s;
      ctx.beginPath();
      ctx.moveTo(seg[0][0], seg[0][1]);
      ctx.lineTo(seg[1][0], seg[1][1]);
      ctx.stroke();
    }

    // Draw fret number badges ONLY for multiples of 3 (3, 6, 9, 12, 15, 18...)
    const fontSize = Math.round(11.5 * s);
    ctx.font = `800 ${fontSize}px ui-monospace, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const win = Array.isArray(best.active_fret_window) ? best.active_fret_window : null;
    for (let k = 1; k < fretLines.length; k++) {
      const fNum = k + fretOffset;
      if (fNum <= 0 || fNum % 3 !== 0) continue;

      const prev = fretLines[k - 1];
      const curr = fretLines[k];
      const m0x = (prev[0][0] + curr[0][0]) * 0.5;
      const m0y = (prev[0][1] + curr[0][1]) * 0.5;
      const m1x = (prev[1][0] + curr[1][0]) * 0.5;
      const m1y = (prev[1][1] + curr[1][1]) * 0.5;

      const cx = (m0x + m1x) * 0.5;
      const cy = (m0y + m1y) * 0.5;
      if (cx < 8 || cx > w - 8 || cy < 8 || cy > h - 8) continue;

      const topIs0 = m0y <= m1y;
      const topX = topIs0 ? m0x : m1x;
      const topY = topIs0 ? m0y : m1y;
      const botX = topIs0 ? m1x : m0x;
      const botY = topIs0 ? m1y : m0y;

      const dx = topX - botX;
      const dy = topY - botY;
      const len = Math.hypot(dx, dy) || 1;
      const nx = dx / len;
      const ny = dy / len;
      const off = 13 * s;

      let lx = topX + nx * off;
      let ly = topY + ny * off;
      if (ly < 14 * s || lx < 14 * s || lx > w - 14 * s) {
        lx = botX - nx * off;
        ly = botY - ny * off;
      }

      const inActive = Boolean(win && fNum >= win[0] && fNum <= win[1]);
      const label = String(fNum);
      const pillW = Math.max(20 * s, ctx.measureText(label).width + 9 * s);
      const pillH = 16.5 * s;

      ctx.fillStyle = "rgba(8, 13, 23, 0.86)";
      ctx.strokeStyle = inActive ? "#fbbf24" : "rgba(56, 189, 248, 0.78)";
      ctx.lineWidth = 1.2 * s;
      ctx.beginPath();
      ctx.roundRect(lx - pillW * 0.5, ly - pillH * 0.5, pillW, pillH, 5 * s);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = inActive ? "#fde047" : "#e0f2fe";
      ctx.fillText(label, lx, ly + 0.5 * s);
    }
    ctx.textBaseline = "alphabetic";

    const drawHand = (pts, color) => {
      if (!pts) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      for (const [a, b] of HAND_CONNECTIONS) {
        ctx.beginPath();
        ctx.moveTo(pts[a][0] * w, pts[a][1] * h);
        ctx.lineTo(pts[b][0] * w, pts[b][1] * h);
        ctx.stroke();
      }
      ctx.fillStyle = color;
      for (const tipIdx of [4, 8, 12, 16, 20]) {
        ctx.beginPath();
        ctx.arc(pts[tipIdx][0] * w, pts[tipIdx][1] * h, 5, 0, Math.PI * 2);
        ctx.fill();
      }
    };

    drawHand(best.left_hand_landmarks, "#10b981");
    drawHand(best.right_hand_landmarks, "#f59e0b");

    const infoEl = this.root.querySelector("#overlay-live-info");
    const winTxt = best.active_fret_window ? `포지션: ${best.active_fret_window[0]}~${best.active_fret_window[1]}F` : "포지션: 추적/유추";
    const strokeTxt = best.detected_stroke === "down" ? "다운(↓)" : best.detected_stroke === "up" ? "업(↑)" : "-";
    const barreTxt = best.is_barre ? " · 바레" : "";
    infoEl.textContent = `${winTxt} · 오른손: ${strokeTxt}${barreTxt}`;
  }
}
