const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],
  [0,5],[5,6],[6,7],[7,8],
  [5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],
  [13,17],[17,18],[18,19],[19,20],[0,17],
];

const ZOOM_MODES = ["off", "guitar", "frethand"];

export class SyncVideoPlayer {
  constructor(root, callbacks) {
    this.root = root;
    this.callbacks = callbacks;
    this.overlays = [];
    this.preflight = null;
    this.showOverlay = true;
    this.zoomMode = "off"; // "off" | "guitar" | "frethand"
    this.calibrating = false;
    this.calibPoints = [];
    this.manualQuad = null;
    this._rafId = null;

    this._cam = { cx: 480, cy: 270, cropW: 960, cropH: 540, initialized: false, lastT: -999 };
    this._viewTransform = { scale: 1, tx: 0, ty: 0, stageW: 640, stageH: 360, vw: 960, vh: 540 };
    this._globalGuitarBox = null;

    this.root.innerHTML = `
      <div class="pane-header">
        <div class="pane-title">
          <span>실제 연주 동영상</span>
          <span id="video-vis-badge" class="badge badge-ok hidden"></span>
        </div>
        <div class="input-group">
          <button class="btn btn-xs btn-sky-soft" id="btn-toggle-overlay">AI 오버레이 ON</button>
          <button class="btn btn-xs" id="btn-toggle-zoom" title="원본 전체 ↔ 기타 전체 확대 ↔ 왼손 운지 클로즈업 전환">🔍 기타 확대 OFF</button>
          <button class="btn btn-xs" id="btn-calibrate-4pt">4점 보정</button>
          <button class="btn btn-xs" id="btn-show-diag" title="사전 진단 리포트 보기">진단</button>
        </div>
      </div>

      <div class="video-stage" id="video-stage">
        <video id="main-video" playsinline></video>
        <canvas id="vision-canvas"></canvas>
        <div id="video-zoom-pill" class="video-zoom-pill hidden"></div>
      </div>

      <div id="calib-guide" class="warn-item hidden" style="margin:0;padding:8px 10px;font-size:12px;">
        <strong>지판 4점 앵커 강체 보정:</strong> ① 너트 6번줄(위) → ② 12프렛 6번줄(위) → ③ 12프렛 1번줄(아래) → ④ 너트 1번줄(아래) 순으로 찍으면, 현재 시점을 기준으로 박스 크기를 잠근 채 연주자 움직임을 양방향 강체(SE2) 추적합니다.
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
    this.zoomPill = this.root.querySelector("#video-zoom-pill");
    this.ctx = this.canvas.getContext("2d");

    this._bindEvents();
    this._ro = new ResizeObserver(() => {
      this._drawOverlayAt(this.video.currentTime || 0);
    });
    this._ro.observe(this.stage);
  }

  _bindEvents() {
    const overlayBtn = this.root.querySelector("#btn-toggle-overlay");
    overlayBtn.addEventListener("click", () => {
      this.showOverlay = !this.showOverlay;
      overlayBtn.textContent = this.showOverlay ? "AI 오버레이 ON" : "AI 오버레이 OFF";
      overlayBtn.className = this.showOverlay ? "btn btn-xs btn-sky-soft" : "btn btn-xs";
      this._drawOverlayAt(this.video.currentTime || 0);
    });

    const zoomBtn = this.root.querySelector("#btn-toggle-zoom");
    zoomBtn.addEventListener("click", () => {
      const next = ZOOM_MODES[(ZOOM_MODES.indexOf(this.zoomMode) + 1) % ZOOM_MODES.length];
      this.setZoomMode(next);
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
        const anchorTime = Number(this.video.currentTime || 0);
        this.exitCalibrationMode();
        this.callbacks.onApplyManualQuad?.(this.manualQuad, anchorTime);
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
      const { scale, tx, ty, vw, vh } = this._viewTransform;
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      const x = Math.max(0, Math.min(vw, (sx - tx) / Math.max(1e-5, scale)));
      const y = Math.max(0, Math.min(vh, (sy - ty) / Math.max(1e-5, scale)));
      if (this.calibPoints.length < 4) {
        this.calibPoints.push([Math.round(x), Math.round(y)]);
      }
      if (this.calibPoints.length === 4) {
        this.root.querySelector("#btn-calib-apply").classList.remove("hidden");
      }
      this._drawCalibrationPoints();
    });

    const syncTick = () => {
      this._drawOverlayAt(this.video.currentTime || 0);
      this.callbacks.onTimeUpdate?.(this.video.currentTime || 0, !this.video.paused);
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
      this._drawOverlayAt(this.video.currentTime || 0);
      this.callbacks.onTimeUpdate?.(this.video.currentTime || 0, !this.video.paused);
    });
    this.video.addEventListener("loadedmetadata", () => {
      this._cam.initialized = false;
      this._precomputeGlobalGuitarBox();
      this._drawOverlayAt(this.video.currentTime || 0);
      this.callbacks.onDurationReady?.(this.video.duration || 0);
    });
  }

  setZoomMode(mode) {
    const clean = ZOOM_MODES.includes(mode) ? mode : "off";
    this.zoomMode = clean;
    this._cam.initialized = false;
    const zoomBtn = this.root.querySelector("#btn-toggle-zoom");
    if (zoomBtn) {
      if (clean === "off") {
        zoomBtn.textContent = "🔍 기타 확대 OFF";
        zoomBtn.className = "btn btn-xs";
      } else if (clean === "guitar") {
        zoomBtn.textContent = "🔍 기타 확대";
        zoomBtn.className = "btn btn-xs btn-sky-soft";
      } else {
        zoomBtn.textContent = "🔍 운지 클로즈업";
        zoomBtn.className = "btn btn-xs btn-amber";
      }
    }
    this._drawOverlayAt(this.video.currentTime || 0);
  }

  loadSession(sessionId, overlays = [], preflight = null) {
    this.overlays = overlays || [];
    this.preflight = preflight || null;
    this._cam.initialized = false;
    this._precomputeGlobalGuitarBox();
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

  _quadBoundsExtended(quad, vw, vh, uLo = -0.14, uHi = 1.50, vPadFrac = 1.1) {
    if (!quad || quad.length !== 4) return null;
    const [p0, p1, p2, p3] = quad;
    const nutMx = 0.5 * (p0[0] + p3[0]);
    const nutMy = 0.5 * (p0[1] + p3[1]);
    const refMx = 0.5 * (p1[0] + p2[0]);
    const refMy = 0.5 * (p1[1] + p2[1]);
    const dx = refMx - nutMx;
    const dy = refMy - nutMy;
    const l12 = Math.hypot(dx, dy) || 1;
    const hNut = Math.hypot(p3[0] - p0[0], p3[1] - p0[1]);
    const h12 = Math.hypot(p2[0] - p1[0], p2[1] - p1[1]);
    const hMid = Math.max(14, 0.5 * (hNut + h12));
    const nx = (-dy / l12) * hMid * (0.5 + vPadFrac);
    const ny = (dx / l12) * hMid * (0.5 + vPadFrac);

    const pts = [];
    for (const u of [uLo, uHi]) {
      const mx = nutMx + dx * u;
      const my = nutMy + dy * u;
      pts.push([mx + nx, my + ny], [mx - nx, my - ny]);
    }
    const xs = pts.map((p) => p[0]);
    const ys = pts.map((p) => p[1]);
    return [
      Math.max(0, Math.min(...xs)),
      Math.max(0, Math.min(...ys)),
      Math.min(vw, Math.max(...xs)),
      Math.min(vh, Math.max(...ys)),
    ];
  }

  _frameGuitarBox(ov, vw, vh) {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    const expand = (bx0, by0, bx1, by1) => {
      x0 = Math.min(x0, bx0);
      y0 = Math.min(y0, by0);
      x1 = Math.max(x1, bx1);
      y1 = Math.max(y1, by1);
    };
    const qb = this._quadBoundsExtended(ov?.fretboard_quad, vw, vh, -0.08, 1.26, 0.72);
    if (qb) expand(qb[0], qb[1], qb[2], qb[3]);
    for (const lms of [ov?.left_hand_landmarks, ov?.right_hand_landmarks]) {
      if (!lms || !lms.length) continue;
      for (const p of lms) {
        const px = p[0] * vw;
        const py = p[1] * vh;
        expand(px, py, px, py);
      }
    }
    if (!Number.isFinite(x0) || x1 - x0 < 20 || y1 - y0 < 20) return null;
    return [Math.max(0, x0), Math.max(0, y0), Math.min(vw, x1), Math.min(vh, y1)];
  }

  _precomputeGlobalGuitarBox() {
    const vw = this.video.videoWidth || 960;
    const vh = this.video.videoHeight || 540;
    const x0s = [], y0s = [], x1s = [], y1s = [];
    for (const ov of this.overlays || []) {
      const b = this._frameGuitarBox(ov, vw, vh);
      if (!b) continue;
      x0s.push(b[0]);
      y0s.push(b[1]);
      x1s.push(b[2]);
      y1s.push(b[3]);
    }
    if (x0s.length >= 3) {
      const pct = (arr, q) => {
        const s = arr.slice().sort((a, b) => a - b);
        return s[Math.min(s.length - 1, Math.max(0, Math.floor((s.length - 1) * q)))];
      };
      this._globalGuitarBox = [pct(x0s, 0.12), pct(y0s, 0.12), pct(x1s, 0.88), pct(y1s, 0.88)];
    } else if (this.preflight?.sample_quad) {
      this._globalGuitarBox = this._quadBoundsExtended(this.preflight.sample_quad, vw, vh, -0.08, 1.26, 0.72);
    } else {
      this._globalGuitarBox = null;
    }
  }

  _computeTargetBox(best, vw, vh, stageAspect) {
    if (this.calibrating || this.zoomMode === "off" || !best) {
      return { cx: vw * 0.5, cy: vh * 0.5, w: vw, h: vh };
    }

    const fitAspect = (cx, cy, rawW, rawH, minWFrac) => {
      let w = Math.max(vw * minWFrac, Math.min(vw, rawW));
      let h = Math.max(rawH, w / stageAspect);
      if (h > vh) {
        h = vh;
        w = Math.min(vw, h * stageAspect);
      } else {
        w = Math.min(vw, h * stageAspect);
      }
      return { cx, cy, w, h };
    };

    if (this.zoomMode === "guitar") {
      const curBox = this._frameGuitarBox(best, vw, vh);
      const glob = this._globalGuitarBox;
      let box = glob || curBox;
      if (glob && curBox) {
        box = [
          0.72 * glob[0] + 0.28 * curBox[0],
          0.72 * glob[1] + 0.28 * curBox[1],
          0.72 * glob[2] + 0.28 * curBox[2],
          0.72 * glob[3] + 0.28 * curBox[3],
        ];
      }
      if (!box) return { cx: vw * 0.5, cy: vh * 0.5, w: vw, h: vh };
      const bw = Math.max(1, box[2] - box[0]);
      const bh = Math.max(1, box[3] - box[1]);
      return fitAspect(
        0.5 * (box[0] + box[2]),
        0.5 * (box[1] + box[3]),
        bw * 1.06,
        bh * 1.08,
        0.40
      );
    }

    // "frethand" close-up centered on fretting left hand + active fretboard region
    const q = best.fretboard_quad;
    let l12 = vw * 0.34;
    let hMid = vh * 0.09;
    let neckCx = vw * 0.55;
    let neckCy = vh * 0.52;
    if (q && q.length === 4) {
      const nutMx = 0.5 * (q[0][0] + q[3][0]);
      const nutMy = 0.5 * (q[0][1] + q[3][1]);
      const refMx = 0.5 * (q[1][0] + q[2][0]);
      const refMy = 0.5 * (q[1][1] + q[2][1]);
      l12 = Math.hypot(refMx - nutMx, refMy - nutMy) || l12;
      hMid = 0.5 * (
        Math.hypot(q[3][0] - q[0][0], q[3][1] - q[0][1]) +
        Math.hypot(q[2][0] - q[1][0], q[2][1] - q[1][1])
      ) || hMid;
      neckCx = nutMx + 0.38 * (refMx - nutMx);
      neckCy = nutMy + 0.38 * (refMy - nutMy);
    }

    let cx = neckCx;
    let cy = neckCy;
    let targetW = Math.max(vw * 0.29, l12 * 0.84);
    let targetH = Math.max(vh * 0.26, hMid * 4.2);

    const lh = best.left_hand_landmarks;
    if (lh && lh.length >= 21) {
      const xs = lh.map((p) => p[0] * vw);
      const ys = lh.map((p) => p[1] * vh);
      const lxMin = Math.min(...xs), lxMax = Math.max(...xs);
      const lyMin = Math.min(...ys), lyMax = Math.max(...ys);
      cx = 0.72 * (0.5 * (lxMin + lxMax)) + 0.28 * neckCx;
      cy = 0.72 * (0.5 * (lyMin + lyMax)) + 0.28 * neckCy;
      targetW = Math.max(targetW, (lxMax - lxMin) * 2.15);
      targetH = Math.max(targetH, (lyMax - lyMin) * 2.05);
    } else if (Array.isArray(best.active_fret_window) && best.fret_lines?.length > 2) {
      const fOff = Math.round(best.fret_offset || 0);
      const fMid = Math.round(0.5 * (best.active_fret_window[0] + best.active_fret_window[1])) - fOff;
      const idx = Math.max(0, Math.min(best.fret_lines.length - 1, fMid));
      const seg = best.fret_lines[idx];
      if (seg) {
        cx = 0.5 * (seg[0][0] + seg[1][0]);
        cy = 0.5 * (seg[0][1] + seg[1][1]);
      }
    }

    return fitAspect(cx, cy, targetW, targetH, 0.29);
  }

  _updateCameraAndViewport(best, tSec, vw, vh) {
    const rect = this.stage.getBoundingClientRect();
    const stageW = Math.max(120, rect.width || 640);
    const stageH = Math.max(68, rect.height || 360);
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const cw = Math.round(stageW * dpr);
    const ch = Math.round(stageH * dpr);
    if (this.canvas.width !== cw || this.canvas.height !== ch) {
      this.canvas.width = cw;
      this.canvas.height = ch;
    }
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const tgt = this._computeTargetBox(best, vw, vh, stageW / stageH);
    const snap = (
      !this._cam.initialized ||
      this.calibrating ||
      this.zoomMode === "off" ||
      Math.abs(tSec - this._cam.lastT) > 0.65
    );

    if (snap) {
      this._cam.cx = tgt.cx;
      this._cam.cy = tgt.cy;
      this._cam.cropW = tgt.w;
      this._cam.cropH = tgt.h;
      this._cam.initialized = true;
    } else {
      const dbFrac = this.zoomMode === "guitar" ? 0.045 : 0.032;
      const alpha = this.zoomMode === "guitar" ? 0.09 : 0.13;
      const outside = (
        Math.abs(tgt.cx - this._cam.cx) > vw * dbFrac ||
        Math.abs(tgt.cy - this._cam.cy) > vh * dbFrac ||
        Math.abs(tgt.w - this._cam.cropW) > vw * (dbFrac + 0.01)
      );
      if (outside) {
        this._cam.cx += (tgt.cx - this._cam.cx) * alpha;
        this._cam.cy += (tgt.cy - this._cam.cy) * alpha;
        this._cam.cropW += (tgt.w - this._cam.cropW) * alpha;
        this._cam.cropH += (tgt.h - this._cam.cropH) * alpha;
      }
    }
    this._cam.lastT = tSec;

    const scale = Math.min(stageW / Math.max(1, this._cam.cropW), stageH / Math.max(1, this._cam.cropH));
    const halfVisW = (stageW * 0.5) / scale;
    const halfVisH = (stageH * 0.5) / scale;
    const clampedCx = halfVisW >= vw * 0.5
      ? vw * 0.5
      : Math.max(halfVisW, Math.min(vw - halfVisW, this._cam.cx));
    const clampedCy = halfVisH >= vh * 0.5
      ? vh * 0.5
      : Math.max(halfVisH, Math.min(vh - halfVisH, this._cam.cy));

    const tx = stageW * 0.5 - clampedCx * scale;
    const ty = stageH * 0.5 - clampedCy * scale;

    this._viewTransform = { scale, tx, ty, stageW, stageH, vw, vh };

    if (this.video.videoWidth > 0 && this.video.videoHeight > 0) {
      this.stage.classList.add("vp-ready");
      this.video.style.width = `${vw}px`;
      this.video.style.height = `${vh}px`;
      this.video.style.transform = `translate3d(${tx.toFixed(2)}px, ${ty.toFixed(2)}px, 0) scale(${scale.toFixed(5)})`;
    }

    if (this.zoomPill) {
      if (this.zoomMode !== "off" && !this.calibrating) {
        const baseScale = Math.min(stageW / vw, stageH / vh);
        const effZoom = scale / Math.max(1e-6, baseScale);
        const label = this.zoomMode === "guitar" ? "기타 확대" : "운지 클로즈업";
        this.zoomPill.textContent = `${label} ${effZoom.toFixed(1)}×`;
        this.zoomPill.classList.remove("hidden");
      } else {
        this.zoomPill.classList.add("hidden");
      }
    }

    return this._viewTransform;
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
    this._cam.initialized = false;
    this._drawOverlayAt(this.video.currentTime || 0);
  }

  _drawCalibrationPoints() {
    const vw = this.video.videoWidth || 960;
    const vh = this.video.videoHeight || 540;
    const vt = this._updateCameraAndViewport(null, this.video.currentTime || 0, vw, vh);
    const { scale, tx, ty, stageW, stageH } = vt;
    const ctx = this.ctx;
    ctx.clearRect(0, 0, stageW, stageH);

    const mapX = (x) => x * scale + tx;
    const mapY = (y) => y * scale + ty;

    this.calibPoints.forEach(([x, y], idx) => {
      const px = mapX(x), py = mapY(y);
      ctx.fillStyle = "#f59e0b";
      ctx.beginPath();
      ctx.arc(px, py, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#fff";
      ctx.font = "bold 13px sans-serif";
      ctx.fillText(String(idx + 1), px + 10, py - 6);
    });
    if (this.calibPoints.length >= 2) {
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(mapX(this.calibPoints[0][0]), mapY(this.calibPoints[0][1]));
      for (let i = 1; i < this.calibPoints.length; i++) {
        ctx.lineTo(mapX(this.calibPoints[i][0]), mapY(this.calibPoints[i][1]));
      }
      if (this.calibPoints.length === 4) ctx.closePath();
      ctx.stroke();
    }
  }

  _findBestOverlay(tSec) {
    if (!this.overlays.length) return null;
    let best = this.overlays[0];
    let bestDiff = Math.abs(best.time_sec - tSec);
    for (let i = 1; i < this.overlays.length; i++) {
      const d = Math.abs(this.overlays[i].time_sec - tSec);
      if (d < bestDiff) {
        best = this.overlays[i];
        bestDiff = d;
      }
    }
    return best;
  }

  _drawOverlayAt(tSec) {
    if (this.calibrating) return;
    const vw = this.video.videoWidth || 960;
    const vh = this.video.videoHeight || 540;
    const best = this._findBestOverlay(tSec);
    const vt = this._updateCameraAndViewport(best, tSec, vw, vh);
    const { scale, tx, ty, stageW, stageH } = vt;

    const ctx = this.ctx;
    ctx.clearRect(0, 0, stageW, stageH);
    if (!this.showOverlay || !best) return;

    const mapX = (x) => x * scale + tx;
    const mapY = (y) => y * scale + ty;

    const s = Math.max(0.85, Math.min(1.45, stageW / 460));
    const fretLines = best.fret_lines || [];
    const fretOffset = Math.round(best.fret_offset || 0);

    ctx.strokeStyle = "rgba(255, 255, 255, 0.36)";
    ctx.lineWidth = 1.05 * s;
    for (const seg of best.string_lines || []) {
      ctx.beginPath();
      ctx.moveTo(mapX(seg[0][0]), mapY(seg[0][1]));
      ctx.lineTo(mapX(seg[1][0]), mapY(seg[1][1]));
      ctx.stroke();
    }

    for (let i = 0; i < fretLines.length; i++) {
      const seg = fretLines[i];
      const fNum = i + fretOffset;
      const isNut = i === 0 && fretOffset === 0;
      const isMult3 = fNum > 0 && fNum % 3 === 0;
      ctx.strokeStyle = isNut
        ? "rgba(248, 250, 252, 0.88)"
        : isMult3
        ? "rgba(56, 189, 248, 0.86)"
        : "rgba(56, 189, 248, 0.44)";
      ctx.lineWidth = (isNut ? 2.1 : isMult3 ? 1.65 : 1.05) * s;
      ctx.beginPath();
      ctx.moveTo(mapX(seg[0][0]), mapY(seg[0][1]));
      ctx.lineTo(mapX(seg[1][0]), mapY(seg[1][1]));
      ctx.stroke();
    }

    // Draw fret number badges ONLY for multiples of 3 (3, 6, 9, 12, 15, 18...)
    const fontSize = Math.round(10.5 * s);
    ctx.font = `800 ${fontSize}px ui-monospace, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const win = Array.isArray(best.active_fret_window) ? best.active_fret_window : null;
    for (let k = 1; k < fretLines.length; k++) {
      const fNum = k + fretOffset;
      if (fNum <= 0 || fNum % 3 !== 0) continue;

      const prev = fretLines[k - 1];
      const curr = fretLines[k];
      const m0x = mapX((prev[0][0] + curr[0][0]) * 0.5);
      const m0y = mapY((prev[0][1] + curr[0][1]) * 0.5);
      const m1x = mapX((prev[1][0] + curr[1][0]) * 0.5);
      const m1y = mapY((prev[1][1] + curr[1][1]) * 0.5);

      const cx = (m0x + m1x) * 0.5;
      const cy = (m0y + m1y) * 0.5;
      if (cx < 6 || cx > stageW - 6 || cy < 6 || cy > stageH - 6) continue;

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
      const off = 12 * s;

      let lx = topX + nx * off;
      let ly = topY + ny * off;
      if (ly < 13 * s || lx < 13 * s || lx > stageW - 13 * s) {
        lx = botX - nx * off;
        ly = botY - ny * off;
      }

      const inActive = Boolean(win && fNum >= win[0] && fNum <= win[1]);
      const label = String(fNum);
      const pillW = Math.max(18 * s, ctx.measureText(label).width + 8 * s);
      const pillH = 15 * s;

      ctx.fillStyle = "rgba(8, 13, 23, 0.88)";
      ctx.strokeStyle = inActive ? "#fbbf24" : "rgba(56, 189, 248, 0.80)";
      ctx.lineWidth = 1.2 * s;
      ctx.beginPath();
      ctx.roundRect(lx - pillW * 0.5, ly - pillH * 0.5, pillW, pillH, 4.5 * s);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = inActive ? "#fde047" : "#e0f2fe";
      ctx.fillText(label, lx, ly + 0.5 * s);
    }
    ctx.textBaseline = "alphabetic";

    const drawHand = (pts, color) => {
      if (!pts) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.9 * s;
      for (const [a, b] of HAND_CONNECTIONS) {
        ctx.beginPath();
        ctx.moveTo(mapX(pts[a][0] * vw), mapY(pts[a][1] * vh));
        ctx.lineTo(mapX(pts[b][0] * vw), mapY(pts[b][1] * vh));
        ctx.stroke();
      }
      ctx.fillStyle = color;
      for (const tipIdx of [4, 8, 12, 16, 20]) {
        ctx.beginPath();
        ctx.arc(mapX(pts[tipIdx][0] * vw), mapY(pts[tipIdx][1] * vh), 4.0 * s, 0, Math.PI * 2);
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
