import { Fretboard3DHandGL, resolveHandFrameData } from "./Fretboard3DHand.js?v=3.0";

const TICKS_PER_QUARTER = 960;
const STRING_LABELS = ["1e", "2B", "3G", "4D", "5A", "6E"];
const FINGER_COLORS = {
  0: "#94a3b8",
  1: "#38bdf8",
  2: "#34d399",
  3: "#fbbf24",
  4: "#f472b6",
};

const SOURCE_LABELS = {
  audio_visual_fused: "오디오+비전 일치",
  partial_fret_anchored: "부분 지판 역산",
  missing_left_hand_ergonomic: "왼손 미노출 유추",
  missing_right_hand_microtiming: "오른손 발음시차 유추",
  audio_only_interpolated: "컷전환 보간 유추",
  user_edited: "수동 교정됨 ✓",
};

const GUITAR_LABELS = {
  acoustic: "통기타",
  electric_clean: "일렉(클린)",
  electric_high_gain: "일렉(하이게인)",
};

const TUNING_MIDI = {
  standard: { 1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40 },
  drop_d: { 1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 38 },
  half_step_down: { 1: 63, 2: 58, 3: 54, 4: 49, 5: 44, 6: 39 },
  full_step_down: { 1: 62, 2: 57, 3: 53, 4: 48, 5: 43, 6: 38 },
  drop_c: { 1: 62, 2: 57, 3: 53, 4: 48, 5: 43, 6: 36 },
  dadgad: { 1: 62, 2: 57, 3: 55, 4: 50, 5: 45, 6: 38 },
  open_d: { 1: 62, 2: 57, 3: 54, 4: 50, 5: 45, 6: 38 },
  open_g: { 1: 62, 2: 59, 3: 55, 4: 50, 5: 43, 6: 38 },
  facgce: { 1: 64, 2: 60, 3: 55, 4: 48, 5: 45, 6: 41 },
};

const TUNING_BADGE_LABELS = {
  standard: "Standard",
  drop_d: "Drop D",
  half_step_down: "Eb",
  full_step_down: "D Standard",
  drop_c: "Drop C",
  dadgad: "DADGAD",
  open_d: "Open D",
  open_g: "Open G",
  facgce: "FACGCE",
  custom: "Custom",
};

const TECH_BUTTONS = [
  { key: "hammer_on", label: "h" },
  { key: "pull_off", label: "p" },
  { key: "slide_up", label: "/" },
  { key: "bend", label: "b" },
  { key: "vibrato", label: "~" },
  { key: "palm_mute", label: "PM" },
];

export class SyncTabViewer {
  constructor(root, callbacks) {
    this.root = root;
    this.callbacks = callbacks;
    this.api = null;
    this.result = null;
    this.bpm = 120;
    this.totalDuration = 8.0;
    this.sessionId = null;
    this.viewMode = "stream"; // "stream" | "pan" | "alphatab" | "3d"
    this.lastScoreViewMode = "stream";
    this.hudMode3D = "detailed"; // "detailed" | "compact" | "off"
    this.showMiniRibbon = true;
    this.ribbonHitTargets = [];
    this.currentTime = 0;
    this.isPlaying = false;
    this.speed = 1.0;
    this.loopEnabled = false;
    this.loopStartBar = 1;
    this.loopEndBar = 2;
    this.midiPreviewEnabled = false;
    this.selectedNoteId = null;
    this.hitTargets = [];
    this.slideAnim = null;
    this._audioCtx = null;
    this._lastAudioCheckTime = 0;
    this._triggeredNoteIds = new Set();

    this.root.innerHTML = `
      <div class="score-toolbar">
        <div class="input-group">
          <div class="seg-group" role="tablist">
            <button class="seg-btn active" data-view="stream">가로 흐름 (고정 기준선)</button>
            <button class="seg-btn" data-view="pan">가로 커서 패닝</button>
            <button class="seg-btn" data-view="alphatab">전체 마디 한눈에</button>
            <button class="seg-btn" data-view="3d">🧊 3D 손·지판</button>
          </div>
          <span id="song-meta-badge" class="meta-pill">120 BPM · 4/4</span>
        </div>

        <div class="input-group">
          <button class="btn btn-xs" id="btn-export-gp5">.gp5</button>
          <button class="btn btn-xs" id="btn-export-xml">MusicXML</button>
          <button class="btn btn-xs" id="btn-export-pdf">PDF</button>
          <button class="btn btn-xs" id="btn-export-mid">MIDI</button>
          <button class="btn btn-xs" id="btn-print-tab">인쇄</button>
        </div>
      </div>

      <div id="score-stage-box" class="score-stage-box">
        <canvas id="horiz-tab-canvas"></canvas>
        <div id="alphatab-surface" class="tab-scroll-box hidden"></div>

        <!-- 3D Opaque Realistic-Skin Hand & Fretboard Stage -->
        <div id="hand3d-stage-wrap" class="hand3d-stage-wrap hidden">
          <div class="hand3d-top-bar">
            <div class="hand3d-bar-group">
              <div class="hand3d-capsule">
                <button type="button" class="hand3d-cam-btn" data-cam="2d">2D</button>
                <button type="button" class="hand3d-cam-btn" data-cam="player">연주자 28°</button>
                <button type="button" class="hand3d-cam-btn active" data-cam="studio">3D Studio</button>
                <button type="button" class="hand3d-cam-btn" data-cam="deep">측면 56°</button>
                <span class="hand3d-sep"></span>
                <button type="button" class="hand3d-icon-btn" id="main-3d-zoom-out" title="축소">−</button>
                <span id="main-3d-zoom-val" class="hand3d-zoom-val">100%</span>
                <button type="button" class="hand3d-icon-btn" id="main-3d-zoom-in" title="확대">+</button>
                <button type="button" class="hand3d-icon-btn" id="main-3d-cam-reset" title="시점 초기화">↺</button>
              </div>
              <span id="main-3d-cam-readout" class="hand3d-readout">PITCH 40° · YAW -10°</span>
            </div>

            <div class="hand3d-bar-group">
              <div class="hand3d-capsule">
                <button type="button" class="hand3d-wood-btn active" data-wood="ebony">Ebony</button>
                <button type="button" class="hand3d-wood-btn" data-wood="maple">Maple</button>
              </div>
              <button type="button" class="hand3d-pill-btn sky" id="btn-3d-hud-mode" title="상세 / 간결 / OFF 전환">라벨: 상세</button>
              <button type="button" class="hand3d-pill-btn green" id="btn-3d-mini-ribbon">미니 타브 ON</button>
            </div>
          </div>

          <div class="hand3d-viewport">
            <canvas id="main-fb3d-gl" class="gvt-gl-stage"></canvas>
            <canvas id="main-fb3d-hud" class="gvt-hud-layer"></canvas>
            <div id="main-gl-fallback" class="gl-fallback-msg hidden">
              이 브라우저는 WebGL2를 지원하지 않아 3D 손·지판을 표시할 수 없습니다. 우측 2D 미니 지판이나 최신 크롬/엣지를 이용해 주세요.
            </div>
            <div class="hand3d-drag-hint">드래그: 3D 회전 · 휠: 줌 · Shift+드래그: 이동</div>
          </div>

          <div id="mini-tab-ribbon" class="mini-tab-ribbon">
            <div class="ribbon-meta">
              <div class="ribbon-meta-top">
                <span id="ribbon-chord-badge" class="badge badge-sky">-</span>
                <span id="ribbon-barre-badge" class="badge badge-warn hidden">바레</span>
                <span id="ribbon-pos-text" class="ribbon-pos-text">1~4F</span>
              </div>
              <div id="ribbon-notes-summary" class="ribbon-notes-summary">-</div>
            </div>
            <div class="ribbon-canvas-wrap">
              <canvas id="mini-tab-ribbon-canvas"></canvas>
            </div>
          </div>
        </div>

        <!-- Top-Right Inferred Stepper Pill -->
        <div id="inferred-stepper-pill" class="inferred-stepper-pill">
          <span id="inferred-count-label" class="inferred-count-label">유추 음표 0개</span>
          <button class="stepper-arrow" id="btn-prev-inferred" title="이전 유추 음표로 이동">◀</button>
          <button class="stepper-arrow" id="btn-next-inferred" title="다음 유추 음표로 이동">▶</button>
        </div>

        <!-- Bottom Floating Context Edit Pill (Shown only when a note is selected) -->
        <div id="context-edit-pill" class="context-edit-pill hidden">
          <div class="ctx-left">
            <span id="ctx-note-title" class="ctx-note-title">E4</span>
            <span id="ctx-note-source" class="badge badge-warn">AI 유추</span>
            <span class="ctx-hint">· 줄 위 점선 숫자 또는 아래 선택:</span>
            <div id="ctx-alt-buttons" style="display:flex;flex-wrap:wrap;gap:4px;"></div>
          </div>

          <div class="ctx-right">
            <div id="ctx-stroke-buttons" style="display:inline-flex;gap:4px;"></div>
            <span class="ctx-divider">|</span>
            <div id="ctx-tech-buttons" style="display:inline-flex;gap:4px;"></div>
            <span class="ctx-divider">|</span>
            <div id="ctx-finger-buttons" style="display:inline-flex;gap:4px;"></div>
            <button class="btn btn-xs" id="ctx-close">닫기</button>
          </div>
        </div>
      </div>

      <div class="transport-bar">
        <div class="transport-left">
          <button class="btn btn-sm" id="btn-restart" title="처음으로">⏮</button>
          <button class="btn btn-sm btn-primary" id="btn-play-pause">▶ 재생</button>
          <span id="transport-time" class="time-readout">00.0s / 00.0s</span>
        </div>

        <div class="transport-slider-wrap">
          <input type="range" id="timeline-slider" min="0" max="10" step="0.02" value="0" />
        </div>

        <div class="transport-right">
          <label style="color:var(--muted);display:inline-flex;align-items:center;gap:5px;">
            배속
            <select id="sel-speed" style="padding:4px 7px;font-size:12px;">
              <option value="0.25">0.25x</option>
              <option value="0.5">0.5x</option>
              <option value="0.75">0.75x</option>
              <option value="1" selected>1.0x</option>
              <option value="1.25">1.25x</option>
            </select>
          </label>

          <div class="loop-box">
            <input type="number" id="loop-start" min="1" value="1" title="반복 시작 마디" />
            <span>~</span>
            <input type="number" id="loop-end" min="1" value="2" title="반복 종료 마디" />
            <button class="btn btn-xs" id="btn-loop-toggle">반복 OFF</button>
          </div>

          <button class="btn btn-xs" id="btn-midi-sound" title="원본 영상과 함께 타브 음을 동시 합성 재생합니다">
            🔇 타브 사운드 OFF
          </button>
        </div>
      </div>
    `;

    this.stageBox = this.root.querySelector("#score-stage-box");
    this.canvas = this.root.querySelector("#horiz-tab-canvas");
    this.ctx = this.canvas.getContext("2d");
    this.surface = this.root.querySelector("#alphatab-surface");
    this.hand3dWrap = this.root.querySelector("#hand3d-stage-wrap");
    this.ribbonEl = this.root.querySelector("#mini-tab-ribbon");
    this.ribbonCanvas = this.root.querySelector("#mini-tab-ribbon-canvas");
    this.ribbonCtx = this.ribbonCanvas.getContext("2d");
    this.slider = this.root.querySelector("#timeline-slider");
    this.contextPill = this.root.querySelector("#context-edit-pill");

    this.main3D = new Fretboard3DHandGL(
      this.root.querySelector("#main-fb3d-gl"),
      this.root.querySelector("#main-fb3d-hud"),
      {
        tiltDeg: 40,
        yawDeg: -10,
        zoom: 1.02,
        compact: false,
        hudMode: this.hudMode3D,
        wood: "ebony",
        onCameraChange: (cam) => {
          const ro = this.root.querySelector("#main-3d-cam-readout");
          if (ro) ro.textContent = `PITCH ${cam.tiltDeg}° · YAW ${cam.yawDeg >= 0 ? "+" : ""}${cam.yawDeg}°`;
          const zv = this.root.querySelector("#main-3d-zoom-val");
          if (zv) zv.textContent = `${Math.round(cam.zoom * 100)}%`;
        },
      }
    );
    if (!this.main3D.ready) {
      this.root.querySelector("#main-gl-fallback")?.classList.remove("hidden");
    }

    this._initAlphaTab();
    this._bindControls();
    this._bind3DControls();

    this.ro = new ResizeObserver(() => this.resizeCanvas());
    this.ro.observe(this.stageBox);
    this.resizeCanvas();
  }

  _initAlphaTab() {
    const at = window.alphaTab;
    this.api = new at.AlphaTabApi(this.surface, {
      core: {
        fontDirectory: "/vendor/alphatab/font/",
        useWorkers: true,
      },
      display: {
        staveProfile: at.StaveProfile.ScoreTab,
        layoutMode: at.LayoutMode.Page,
      },
      player: {
        enablePlayer: true,
        enableCursor: true,
        enableUserInteraction: true,
        scrollElement: this.surface,
        soundFont: "/vendor/alphatab/soundfont/sonivox.sf2",
      },
    });

    this.api.beatMouseDown.on((beat) => {
      if (!beat) return;
      const sec = this.tickToSec(beat.absolutePlaybackStart || 0);
      this.callbacks.onSeekVideo?.(sec);
    });
  }

  _bindControls() {
    this.root.querySelectorAll("[data-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.setViewMode(btn.getAttribute("data-view"));
      });
    });

    this.root.querySelector("#btn-play-pause").addEventListener("click", () => {
      this._ensureAudio();
      this.callbacks.onTogglePlay?.();
    });

    this.root.querySelector("#btn-restart").addEventListener("click", () => {
      this._triggeredNoteIds.clear();
      this.callbacks.onSeekVideo?.(0);
    });

    this.slider.addEventListener("input", (e) => {
      const sec = parseFloat(e.target.value) || 0;
      this._triggeredNoteIds.clear();
      if (this.result?.notes) {
        this.result.notes.forEach((n) => {
          if (n.time_sec < sec) this._triggeredNoteIds.add(n.id);
        });
      }
      this.callbacks.onSeekVideo?.(sec);
    });

    this.root.querySelector("#sel-speed").addEventListener("change", (e) => {
      this.speed = parseFloat(e.target.value) || 1.0;
      this.callbacks.onSpeedChange?.(this.speed);
      if (this.api) this.api.playbackSpeed = this.speed;
    });

    const loopBtn = this.root.querySelector("#btn-loop-toggle");
    loopBtn.addEventListener("click", () => {
      this.loopStartBar = Math.max(1, parseInt(this.root.querySelector("#loop-start").value || "1", 10));
      this.loopEndBar = Math.max(this.loopStartBar, parseInt(this.root.querySelector("#loop-end").value || "2", 10));
      this.loopEnabled = !this.loopEnabled;
      loopBtn.textContent = this.loopEnabled ? "반복 ON" : "반복 OFF";
      loopBtn.className = this.loopEnabled ? "btn btn-xs btn-primary" : "btn btn-xs";
      this.drawHorizontalCanvas();
    });

    const soundBtn = this.root.querySelector("#btn-midi-sound");
    soundBtn.addEventListener("click", () => {
      this.midiPreviewEnabled = !this.midiPreviewEnabled;
      soundBtn.textContent = this.midiPreviewEnabled ? "🔊 타브 사운드 ON" : "🔇 타브 사운드 OFF";
      soundBtn.className = this.midiPreviewEnabled ? "btn btn-xs btn-sky-soft" : "btn btn-xs";
      if (this.midiPreviewEnabled) this._ensureAudio();
      if (this.api) {
        this.api.masterVolume = this.midiPreviewEnabled && this.viewMode === "alphatab" ? 0.65 : 0.0;
        if (!this.midiPreviewEnabled && this.api.playerState === 1) this.api.pause();
      }
    });

    this.root.querySelector("#btn-prev-inferred").addEventListener("click", () => this._jumpInferred(-1));
    this.root.querySelector("#btn-next-inferred").addEventListener("click", () => this._jumpInferred(1));
    this.root.querySelector("#ctx-close").addEventListener("click", () => {
      this.selectedNoteId = null;
      this._updateContextPill();
      this.callbacks.onSelectNote?.(null);
      this.drawHorizontalCanvas();
    });

    const download = (fmt) => {
      if (!this.sessionId) return;
      window.open(`/api/export/${this.sessionId}/${fmt}`, "_blank");
    };
    this.root.querySelector("#btn-export-gp5").addEventListener("click", () => download("gp5"));
    this.root.querySelector("#btn-export-xml").addEventListener("click", () => download("musicxml"));
    this.root.querySelector("#btn-export-pdf").addEventListener("click", () => download("pdf"));
    this.root.querySelector("#btn-export-mid").addEventListener("click", () => download("mid"));
    this.root.querySelector("#btn-print-tab").addEventListener("click", () => {
      if (this.viewMode !== "alphatab") this.setViewMode("alphatab");
      setTimeout(() => window.print(), 120);
    });

    // Canvas click: ghost alternative / note select / timeline seek
    this.canvas.addEventListener("click", (e) => {
      if (!this.result) return;
      const rect = this.canvas.getBoundingClientRect();
      const cx = e.clientX - rect.left;
      const cy = e.clientY - rect.top;

      const hit = this.hitTargets.find((t) => Math.hypot(cx - t.x, cy - t.y) <= t.r);
      if (hit) {
        if (hit.kind === "ghost") {
          const prevS = hit.note.string;
          this.slideAnim = { noteId: hit.note.id, fromS: prevS, toS: hit.string, startMs: performance.now() };
          this._playPluck(hit.string, hit.fret, 0.45);
          this.callbacks.onPatchNote?.(hit.note.id, { string: hit.string, fret: hit.fret });
          return;
        }
        if (hit.kind === "note") {
          this.selectedNoteId = hit.note.id;
          this._playPluck(hit.note.string, hit.note.fret, 0.4);
          this._updateContextPill();
          this.callbacks.onSelectNote?.(hit.note);
          this.callbacks.onSeekVideo?.(hit.note.time_sec);
          this.drawHorizontalCanvas();
          return;
        }
      }

      const { leftGutter, xToTime } = this._getCoordMapper(rect.width);
      if (cx > leftGutter) {
        const targetSec = Math.max(0, Math.min(this.totalDuration, xToTime(cx)));
        this.selectedNoteId = null;
        this._updateContextPill();
        this.callbacks.onSelectNote?.(null);
        this.callbacks.onSeekVideo?.(targetSec);
      }
    });
  }

  _bind3DControls() {
    this.root.querySelectorAll(".hand3d-cam-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.root.querySelectorAll(".hand3d-cam-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.main3D?.setCameraPreset(btn.getAttribute("data-cam"));
      });
    });

    this.root.querySelector("#main-3d-zoom-out")?.addEventListener("click", () => {
      this.main3D?.adjustZoom(-0.12);
    });
    this.root.querySelector("#main-3d-zoom-in")?.addEventListener("click", () => {
      this.main3D?.adjustZoom(0.12);
    });
    this.root.querySelector("#main-3d-cam-reset")?.addEventListener("click", () => {
      this.root.querySelectorAll(".hand3d-cam-btn").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-cam") === "studio");
      });
      this.main3D?.setCameraPreset("studio");
    });

    this.root.querySelectorAll(".hand3d-wood-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.setWoodTheme(btn.getAttribute("data-wood"), true);
      });
    });

    const hudCycle = ["detailed", "compact", "off"];
    const hudLabels = { detailed: "라벨: 상세", compact: "라벨: 간결", off: "라벨: OFF" };
    this.root.querySelector("#btn-3d-hud-mode")?.addEventListener("click", (e) => {
      const next = hudCycle[(hudCycle.indexOf(this.hudMode3D) + 1) % hudCycle.length];
      this.hudMode3D = next;
      if (this.main3D) this.main3D.hudMode = next;
      e.currentTarget.textContent = hudLabels[next];
      if (this.viewMode === "3d") this.render3DStage();
    });

    this.root.querySelector("#btn-3d-mini-ribbon")?.addEventListener("click", (e) => {
      this.showMiniRibbon = !this.showMiniRibbon;
      this.ribbonEl?.classList.toggle("hidden", !this.showMiniRibbon);
      this.stageBox.classList.toggle("no-ribbon", !this.showMiniRibbon);
      e.currentTarget.textContent = this.showMiniRibbon ? "미니 타브 ON" : "미니 타브 OFF";
      e.currentTarget.classList.toggle("green", this.showMiniRibbon);
      if (this.viewMode === "3d") this.render3DStage();
    });

    this.ribbonCanvas?.addEventListener("click", (e) => {
      if (!this.result) return;
      const rect = this.ribbonCanvas.getBoundingClientRect();
      const cx = e.clientX - rect.left;
      const cy = e.clientY - rect.top;
      const hit = this.ribbonHitTargets.find((t) => Math.hypot(cx - t.x, cy - t.y) <= t.r);
      if (hit) {
        this.selectedNoteId = hit.note.id;
        this._playPluck(hit.note.string, hit.note.fret, 0.4);
        this._updateContextPill();
        this.callbacks.onSelectNote?.(hit.note);
        this.callbacks.onSeekVideo?.(hit.note.time_sec);
        this.render3DStage();
        return;
      }
      const padL = 22;
      const padR = 12;
      if (cx > padL) {
        const frac = (cx - padL) / Math.max(40, rect.width - padL - padR);
        const targetSec = Math.max(0, Math.min(this.totalDuration, this.currentTime - 1.2 + frac * 6.0));
        this.selectedNoteId = null;
        this._updateContextPill();
        this.callbacks.onSelectNote?.(null);
        this.callbacks.onSeekVideo?.(targetSec);
      }
    });
  }

  setWoodTheme(wood, notify = false) {
    const clean = wood === "maple" ? "maple" : "ebony";
    if (this.main3D) this.main3D.wood = clean;
    this.root.querySelectorAll(".hand3d-wood-btn").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-wood") === clean);
    });
    if (this.viewMode === "3d") this.render3DStage();
    if (notify) this.callbacks.onWoodChange?.(clean);
  }

  setLeftHanded(flag) {
    if (!this.main3D) return;
    const nextLeft = Boolean(flag);
    if (this.main3D.leftHand !== nextLeft) {
      this.main3D.leftHand = nextLeft;
      this.main3D.yawDeg = Math.abs(this.main3D.yawDeg) * (nextLeft ? 1 : -1);
      this.main3D._staticKey = "";
    }
    if (this.viewMode === "3d") this.render3DStage();
  }

  toggle3DView() {
    this.setViewMode(this.viewMode === "3d" ? this.lastScoreViewMode : "3d");
  }

  setViewMode(mode) {
    if (mode !== "3d") {
      this.lastScoreViewMode = mode;
    }
    this.viewMode = mode;
    this.root.querySelectorAll("[data-view]").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-view") === mode);
    });

    const isAlphaTab = mode === "alphatab";
    const is3D = mode === "3d";
    this.stageBox.classList.toggle("mode-3d", is3D);
    this.stageBox.classList.toggle("no-ribbon", !this.showMiniRibbon);
    this.canvas.classList.toggle("hidden", isAlphaTab || is3D);
    this.surface.classList.toggle("hidden", !isAlphaTab);
    this.hand3dWrap.classList.toggle("hidden", !is3D);
    this.root.querySelector("#inferred-stepper-pill").classList.toggle("hidden", isAlphaTab);
    if (isAlphaTab) {
      this.contextPill.classList.add("hidden");
      try {
        this.api?.render();
      } catch {
        // ignore if score not yet loaded
      }
    } else if (is3D) {
      this._updateContextPill();
      this.render3DStage();
    } else {
      this._updateContextPill();
      this.resizeCanvas();
    }
    this.callbacks.onViewModeChange?.(mode);
  }

  setDuration(dur) {
    if (dur && Number.isFinite(dur) && dur > 0) {
      this.totalDuration = dur;
      this.slider.max = String(dur);
      this._updateTimeReadout();
    }
  }

  async loadResult(sessionId, result, reloadAlphaTab = true) {
    this.sessionId = sessionId;
    this.result = result;
    this.bpm = result.bpm || 120;

    const maxNoteEnd = (result.notes || []).reduce(
      (mx, n) => Math.max(mx, n.time_sec + n.duration_sec),
      0
    );
    if (maxNoteEnd > this.totalDuration) {
      this.totalDuration = Math.ceil(maxNoteEnd + 0.5);
    }
    this.slider.max = String(Math.max(1, this.totalDuration));

    const gLbl = GUITAR_LABELS[result.guitar_type] || result.guitar_type;
    const capoTxt = result.capo > 0 ? ` · Capo ${result.capo}` : "";
    let tuningTxt = "";
    if ((result.tuning && result.tuning !== "standard") || result.tuning_auto_detected) {
      const tShort =
        result.tuning === "custom" && result.tuning_label
          ? result.tuning_label
          : TUNING_BADGE_LABELS[result.tuning] || result.tuning_label || result.tuning;
      tuningTxt = ` · ${tShort}${result.tuning_auto_detected ? "(자동)" : ""}`;
    }
    this.root.querySelector("#song-meta-badge").textContent =
      `${Math.round(this.bpm)} BPM · 4/4 · ${gLbl}${tuningTxt}${capoTxt}`;

    const maxFret = (result.notes || []).reduce((mx, n) => Math.max(mx, n.fret || 0), 15);
    if (this.main3D) {
      this.main3D.setMaxFrets(Math.max(17, Math.min(24, maxFret + 1)));
      this.setLeftHanded(result.left_handed);
    }

    this._updateInferredCounter();
    this._updateContextPill();
    this._updateTimeReadout();
    if (this.viewMode === "3d") {
      this.render3DStage();
    } else {
      this.drawHorizontalCanvas();
    }

    if (reloadAlphaTab) {
      await this._loadAlphaTabGp5(sessionId);
    }
  }

  async _loadAlphaTabGp5(sessionId) {
    const resp = await fetch(`/api/export/${sessionId}/gp5?t=${Date.now()}`);
    if (!resp.ok) throw new Error("GP5 악보 데이터를 불러오지 못했습니다.");
    const buf = await resp.arrayBuffer();
    this.api.load(new Uint8Array(buf));
    this.api.masterVolume = this.midiPreviewEnabled && this.viewMode === "alphatab" ? 0.65 : 0.0;
  }

  _updateInferredCounter() {
    const cnt = this.result ? this.result.inferred_note_count : 0;
    const el = this.root.querySelector("#inferred-count-label");
    el.textContent = cnt > 0 ? `⚠ 유추 음표 ${cnt}개` : "✓ 유추 검토 완료";
    el.style.color = cnt > 0 ? "#fbbf24" : "#6ee7b7";
  }

  _jumpInferred(dir) {
    if (!this.result?.notes?.length) return;
    const infNotes = this.result.notes.filter((n) => n.is_inferred);
    const pool = infNotes.length ? infNotes : this.result.notes;
    const idx = pool.findIndex((n) => n.id === this.selectedNoteId);
    const target = pool[idx === -1 ? 0 : (idx + dir + pool.length) % pool.length];
    this.selectedNoteId = target.id;
    this._playPluck(target.string, target.fret, 0.45);
    this._updateContextPill();
    this.callbacks.onSelectNote?.(target);
    this.callbacks.onSeekVideo?.(target.time_sec);
    if (this.viewMode === "3d") this.render3DStage();
    else this.drawHorizontalCanvas();
  }

  _updateContextPill() {
    if (!this.result || this.viewMode === "alphatab") {
      this.contextPill.classList.add("hidden");
      return;
    }
    const note = (this.result.notes || []).find((n) => n.id === this.selectedNoteId);
    if (!note) {
      this.contextPill.classList.add("hidden");
      return;
    }
    this.contextPill.classList.remove("hidden");

    this.root.querySelector("#ctx-note-title").textContent =
      `${note.note_name} (${note.string}줄 ${note.fret}F)`;

    const srcEl = this.root.querySelector("#ctx-note-source");
    srcEl.textContent = SOURCE_LABELS[note.inference_source] || note.inference_source;
    srcEl.className = note.is_inferred
      ? "badge badge-warn"
      : note.inference_source === "user_edited"
      ? "badge badge-ok"
      : "badge badge-sky";

    // Alternative positions (current + alternatives)
    const altBox = this.root.querySelector("#ctx-alt-buttons");
    const alts = [
      { string: note.string, fret: note.fret, current: true },
      ...(note.alternatives || []).map((a) => ({ string: a.string, fret: a.fret, current: false })),
    ].sort((a, b) => a.string - b.string);

    altBox.innerHTML = alts
      .map(
        (a) =>
          `<button class="pill-choice ${a.current ? "active" : ""}" data-str="${a.string}" data-fret="${a.fret}">${a.string}줄 ${a.fret}F</button>`
      )
      .join("");
    altBox.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const s = parseInt(btn.getAttribute("data-str"), 10);
        const f = parseInt(btn.getAttribute("data-fret"), 10);
        if (s === note.string && f === note.fret) return;
        this.slideAnim = { noteId: note.id, fromS: note.string, toS: s, startMs: performance.now() };
        this._playPluck(s, f, 0.45);
        this.callbacks.onPatchNote?.(note.id, { string: s, fret: f });
      });
    });

    // Stroke buttons
    const stBox = this.root.querySelector("#ctx-stroke-buttons");
    stBox.innerHTML = [
      { val: "down", lbl: "↓" },
      { val: "up", lbl: "↑" },
    ]
      .map(
        (st) =>
          `<button class="pill-choice ${note.stroke === st.val ? "active" : ""}" data-st="${st.val}">${st.lbl}</button>`
      )
      .join("");
    stBox.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const val = btn.getAttribute("data-st");
        this.callbacks.onPatchNote?.(note.id, { stroke: note.stroke === val ? "none" : val });
      });
    });

    // Technique buttons
    const tcBox = this.root.querySelector("#ctx-tech-buttons");
    const activeTechs = new Set(note.techniques || []);
    tcBox.innerHTML = TECH_BUTTONS.map(
      (tb) =>
        `<button class="pill-choice ${activeTechs.has(tb.key) ? "active-pink" : ""}" data-tc="${tb.key}">${tb.label}</button>`
    ).join("");
    tcBox.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.getAttribute("data-tc");
        const next = new Set(note.techniques || []);
        if (next.has(key)) next.delete(key);
        else next.add(key);
        this.callbacks.onPatchNote?.(note.id, { techniques: Array.from(next) });
      });
    });

    // Finger buttons (1..4)
    const fgBox = this.root.querySelector("#ctx-finger-buttons");
    fgBox.innerHTML = [1, 2, 3, 4]
      .map(
        (fg) =>
          `<button class="finger-dot-btn" data-fg="${fg}" style="background:${FINGER_COLORS[fg]};opacity:${
            note.finger === fg ? 1 : 0.35
          };">${fg}</button>`
      )
      .join("");
    fgBox.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const fg = parseInt(btn.getAttribute("data-fg"), 10);
        this.callbacks.onPatchNote?.(note.id, { finger: note.finger === fg ? 0 : fg });
      });
    });
  }

  // --- Audio Synthesis for Note Previews & Optional Tab Sound ---
  _ensureAudio() {
    if (!this._audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC) this._audioCtx = new AC();
    }
    if (this._audioCtx && this._audioCtx.state === "suspended") {
      this._audioCtx.resume();
    }
  }

  _playPluck(stringNum, fretNum, durSec = 0.45) {
    this._ensureAudio();
    if (!this._audioCtx) return;
    const tuningList = this.result?.tuning_midi;
    const tuning = TUNING_MIDI[this.result?.tuning || "standard"] || TUNING_MIDI.standard;
    const capo = this.result?.capo || 0;
    const openMidi =
      Array.isArray(tuningList) && tuningList.length === 6
        ? tuningList[6 - stringNum]
        : tuning[stringNum] || 55;
    const midi = openMidi + capo + fretNum;
    const freq = 440 * Math.pow(2, (midi - 69) / 12);
    const now = this._audioCtx.currentTime;
    const dur = Math.min(1.6, Math.max(0.2, durSec));

    const osc1 = this._audioCtx.createOscillator();
    const osc2 = this._audioCtx.createOscillator();
    const flt = this._audioCtx.createBiquadFilter();
    const gain = this._audioCtx.createGain();

    osc1.type = "triangle";
    osc2.type = "sawtooth";
    osc1.frequency.setValueAtTime(freq, now);
    osc2.frequency.setValueAtTime(freq * 1.002, now);

    flt.type = "lowpass";
    flt.frequency.setValueAtTime(2200, now);
    flt.frequency.exponentialRampToValueAtTime(420, now + dur);

    gain.gain.setValueAtTime(0.001, now);
    gain.gain.linearRampToValueAtTime(0.08, now + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.0008, now + dur);

    osc1.connect(flt);
    osc2.connect(flt);
    flt.connect(gain);
    gain.connect(this._audioCtx.destination);
    osc1.start(now);
    osc2.start(now);
    osc1.stop(now + dur + 0.02);
    osc2.stop(now + dur + 0.02);
  }

  // --- Time Sync with Video ---
  secToTick(sec) {
    return Math.max(0, Math.round((sec / (60.0 / Math.max(40, this.bpm))) * TICKS_PER_QUARTER));
  }

  tickToSec(tick) {
    return (tick / TICKS_PER_QUARTER) * (60.0 / Math.max(40, this.bpm));
  }

  syncWithVideoTime(sec, isPlaying) {
    const prevTime = this.currentTime;
    this.currentTime = sec;
    this.isPlaying = isPlaying;

    const barSec = (60.0 / Math.max(40, this.bpm)) * 4;
    if (this.loopEnabled && isPlaying) {
      const startSec = (this.loopStartBar - 1) * barSec;
      const endSec = this.loopEndBar * barSec;
      if (sec < startSec || sec >= endSec) {
        this._triggeredNoteIds.clear();
        this.callbacks.onSeekVideo?.(startSec);
        this.currentTime = startSec;
      }
    }

    if (this.midiPreviewEnabled && isPlaying && this.viewMode !== "alphatab" && this.result?.notes) {
      if (this.currentTime < prevTime - 0.15) {
        this._triggeredNoteIds.clear();
      }
      for (const n of this.result.notes) {
        if (!this._triggeredNoteIds.has(n.id) && n.time_sec >= prevTime - 0.03 && n.time_sec <= this.currentTime + 0.02) {
          this._triggeredNoteIds.add(n.id);
          this._playPluck(n.string, n.fret, n.duration_sec / Math.max(0.25, this.speed));
        }
      }
    }

    this.slider.value = String(Math.min(parseFloat(this.slider.max || "10"), this.currentTime));
    this._updateTimeReadout();

    if (this.viewMode === "alphatab" && this.api) {
      this.api.tickPosition = this.secToTick(this.currentTime);
    } else if (this.viewMode === "3d") {
      this.render3DStage();
    } else {
      this.drawHorizontalCanvas();
    }
  }

  onVideoPlayState(isPlaying) {
    this.isPlaying = isPlaying;
    const btn = this.root.querySelector("#btn-play-pause");
    btn.textContent = isPlaying ? "⏸ 일시정지" : "▶ 재생";

    if (this.api && this.midiPreviewEnabled && this.viewMode === "alphatab") {
      if (isPlaying) this.api.play();
      else this.api.pause();
    }
    if (this.viewMode === "3d") {
      this.render3DStage();
    } else {
      this.drawHorizontalCanvas();
    }
  }

  render3DStage() {
    if (this.viewMode !== "3d" || !this.main3D) return;
    const selectedNote = (this.result?.notes || []).find((n) => n.id === this.selectedNoteId) || null;
    const frame = resolveHandFrameData(this.result, this.currentTime, selectedNote, this.isPlaying);
    const info = this.main3D.render(frame) || { minDispF: 1, maxDispF: 4, barreInfo: null };

    const activeNotes = frame.activeNotes || [];
    const activeChord = (this.result?.chords_timeline || []).find(
      (c) => this.currentTime >= c.time_sec && this.currentTime <= c.time_sec + Math.max(0.4, c.duration_sec)
    );
    const chordTxt =
      activeChord?.chord_name ||
      activeNotes.find((n) => n.chord_name)?.chord_name ||
      activeNotes[0]?.note_name ||
      "-";
    const posTxt = `${info.minDispF}~${info.maxDispF}F`;

    const cBadge = this.root.querySelector("#ribbon-chord-badge");
    const bBadge = this.root.querySelector("#ribbon-barre-badge");
    const pTxt = this.root.querySelector("#ribbon-pos-text");
    const sTxt = this.root.querySelector("#ribbon-notes-summary");
    if (cBadge) cBadge.textContent = chordTxt;
    if (bBadge) bBadge.classList.toggle("hidden", !info.barreInfo);
    if (pTxt) pTxt.textContent = posTxt;
    if (sTxt) {
      sTxt.textContent =
        activeNotes
          .slice()
          .sort((a, b) => b.string - a.string)
          .map((n) => `${n.string}s:${n.fret}f`)
          .join(" · ") || "-";
    }

    this._drawMiniTabRibbon(activeNotes);
  }

  _drawMiniTabRibbon(activeNotes) {
    if (!this.showMiniRibbon || !this.ribbonCanvas) return;
    const rect = this.ribbonCanvas.getBoundingClientRect();
    if (rect.width < 40 || rect.height < 20) return;
    const w = Math.floor(rect.width);
    const h = Math.floor(rect.height);
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (this.ribbonCanvas.width !== Math.floor(w * dpr) || this.ribbonCanvas.height !== Math.floor(h * dpr)) {
      this.ribbonCanvas.width = Math.floor(w * dpr);
      this.ribbonCanvas.height = Math.floor(h * dpr);
    }
    const ctx = this.ribbonCtx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.ribbonHitTargets = [];

    ctx.fillStyle = "#060a12";
    ctx.fillRect(0, 0, w, h);

    const padL = 22;
    const padR = 12;
    const padT = 10;
    const padB = 10;
    const sy = (s) => padT + ((s - 1) / 5) * (h - padT - padB);
    for (let s = 1; s <= 6; s++) {
      ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, sy(s));
      ctx.lineTo(w - padR, sy(s));
      ctx.stroke();
    }

    const tToX = (t) => padL + ((t - (this.currentTime - 1.2)) / 6.0) * (w - padL - padR);
    const px = tToX(this.currentTime);
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, 4);
    ctx.lineTo(px, h - 4);
    ctx.stroke();

    const activeIds = new Set((activeNotes || []).map((n) => n.id));
    (this.result?.notes || []).forEach((n) => {
      const x = tToX(n.time_sec);
      if (x < padL - 10 || x > w - padR + 10) return;
      const y = sy(n.string);
      const col = FINGER_COLORS[n.finger || 0] || "#38bdf8";
      const isAct = activeIds.has(n.id);
      const isSel = n.id === this.selectedNoteId;
      ctx.fillStyle = isAct ? col : "rgba(15, 23, 42, 0.9)";
      ctx.strokeStyle = isSel ? "#ffffff" : col;
      ctx.lineWidth = isSel ? 2.2 : isAct ? 1.8 : 1.2;
      ctx.beginPath();
      ctx.arc(x, y, isAct || isSel ? 7.6 : 6.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = isAct ? "#090d16" : col;
      ctx.font = "800 9.5px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(n.fret), x, y + 0.5);
      this.ribbonHitTargets.push({ x, y, r: 9.5, note: n });
    });
    ctx.textBaseline = "alphabetic";
  }

  _updateTimeReadout() {
    const el = this.root.querySelector("#transport-time");
    el.textContent = `${this.currentTime.toFixed(1).padStart(4, "0")}s / ${this.totalDuration.toFixed(1).padStart(4, "0")}s`;
  }

  resizeCanvas() {
    const rect = this.stageBox.getBoundingClientRect();
    const w = Math.max(360, Math.floor(rect.width || 800));
    const h = 442;
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.floor(w * dpr);
    this.canvas.height = Math.floor(h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this._logicalW = w;
    this._logicalH = h;
    if (this.viewMode === "3d") {
      this.render3DStage();
    } else {
      this.drawHorizontalCanvas();
    }
  }

  _getCoordMapper(w) {
    const pxPerSec = 175;
    const leftGutter = 46;
    if (this.viewMode === "stream") {
      const playheadX = Math.max(110, w * 0.25);
      return {
        leftGutter,
        pxPerSec,
        playheadX,
        timeToX: (t) => playheadX + (t - this.currentTime) * pxPerSec,
        xToTime: (x) => this.currentTime + (x - playheadX) / pxPerSec,
      };
    }
    const usableW = Math.max(220, w - 80);
    const visSec = usableW / pxPerSec;
    const maxStart = Math.max(0, this.totalDuration - visSec + 0.5);
    const camStart = Math.max(0, Math.min(maxStart, this.currentTime - visSec * 0.32));
    return {
      leftGutter,
      pxPerSec,
      playheadX: leftGutter + (this.currentTime - camStart) * pxPerSec,
      timeToX: (t) => leftGutter + (t - camStart) * pxPerSec,
      xToTime: (x) => camStart + (x - leftGutter) / pxPerSec,
    };
  }

  drawHorizontalCanvas() {
    if (this.viewMode === "alphatab" || this.viewMode === "3d") return;
    const w = this._logicalW || 800;
    const h = this._logicalH || 442;
    const ctx = this.ctx;
    this.hitTargets = [];

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#0a0f1a";
    ctx.fillRect(0, 0, w, h);

    const { leftGutter, timeToX, playheadX } = this._getCoordMapper(w);
    const staffTop = 86;
    const stringGap = this.selectedNoteId ? 50 : 54;
    const staffBottom = staffTop + 5 * stringGap;

    const notes = (this.result && this.result.notes) || [];
    const chords = (this.result && this.result.chords_timeline) || [];
    const beatSec = 60.0 / Math.max(40, this.bpm);
    const barSec = beatSec * 4;
    const totalBars = Math.max(1, Math.ceil(Math.max(this.totalDuration, 4.0) / barSec));

    ctx.save();
    ctx.beginPath();
    ctx.rect(leftGutter - 4, 0, w - leftGutter + 4, h);
    ctx.clip();

    // A-B Loop Highlight
    if (this.loopEnabled) {
      const lx0 = timeToX((this.loopStartBar - 1) * barSec);
      const lx1 = timeToX(this.loopEndBar * barSec);
      ctx.fillStyle = "rgba(56, 189, 248, 0.08)";
      ctx.fillRect(lx0, 0, lx1 - lx0, h);
    }

    // Measure bars, beat lines, inferred shading & chord labels
    for (let m = 0; m < totalBars; m++) {
      const t0 = m * barSec;
      const t1 = t0 + barSec;
      const x0 = timeToX(t0);
      const x1 = timeToX(t1);
      if (x1 < leftGutter - 30 || x0 > w + 30) continue;

      const barInferred = notes.some((n) => n.is_inferred && n.time_sec >= t0 && n.time_sec < t1);
      if (barInferred) {
        ctx.fillStyle = "rgba(245, 158, 11, 0.11)";
        ctx.fillRect(x0, staffTop - 22, x1 - x0, staffBottom - staffTop + 44);
        ctx.strokeStyle = "rgba(245, 158, 11, 0.5)";
        ctx.setLineDash([5, 4]);
        ctx.strokeRect(x0, staffTop - 22, x1 - x0, staffBottom - staffTop + 44);
        ctx.setLineDash([]);
      }

      ctx.strokeStyle = "rgba(142, 160, 188, 0.35)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(x0, staffTop - 16);
      ctx.lineTo(x0, staffBottom + 16);
      ctx.stroke();

      for (let b = 1; b < 4; b++) {
        const bx = timeToX(t0 + b * beatSec);
        ctx.strokeStyle = "rgba(142, 160, 188, 0.12)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(bx, staffTop);
        ctx.lineTo(bx, staffBottom);
        ctx.stroke();
      }

      ctx.fillStyle = "#8ea0bc";
      ctx.font = "600 12px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(`M${m + 1}`, x0 + 8, 30);
    }

    chords.forEach((ch) => {
      const cx = timeToX(ch.time_sec);
      if (cx < leftGutter - 40 || cx > w + 40) return;
      ctx.fillStyle = ch.is_inferred ? "#fbbf24" : "#38bdf8";
      ctx.font = "700 15px sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(ch.chord_name, cx + 2, 50);
    });

    // 6 Guitar Strings with live vibration wave
    for (let s = 1; s <= 6; s++) {
      const sy = staffTop + (s - 1) * stringGap;
      const hitN = notes.find(
        (n) => n.string === s && this.currentTime >= n.time_sec && this.currentTime - n.time_sec < 0.36
      );
      ctx.strokeStyle = hitN ? "#38bdf8" : "rgba(148, 163, 184, 0.34)";
      ctx.lineWidth = 1.1 + (s - 1) * 0.28;
      ctx.beginPath();

      if (hitN && this.isPlaying) {
        const amp = Math.exp(-(this.currentTime - hitN.time_sec) * 8.5) * 4.5;
        for (let px = leftGutter; px <= w; px += 6) {
          const wy = sy + Math.sin(px * 0.15 + this.currentTime * 62) * amp * Math.exp(-Math.abs(px - playheadX) / 170);
          if (px === leftGutter) ctx.moveTo(px, wy);
          else ctx.lineTo(px, wy);
        }
      } else {
        ctx.moveTo(leftGutter - 4, sy);
        ctx.lineTo(w, sy);
      }
      ctx.stroke();
    }

    // Direct On-String Ghost Alternatives for Selected Note
    const selNote = notes.find((n) => n.id === this.selectedNoteId);
    if (selNote) {
      const gx = timeToX(selNote.time_sec);
      if (gx >= leftGutter - 18 && gx <= w + 18) {
        ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(gx, staffTop - 10);
        ctx.lineTo(gx, staffBottom + 10);
        ctx.stroke();
        ctx.setLineDash([]);

        const occupied = new Set(
          notes
            .filter((o) => o.id !== selNote.id && Math.abs(o.time_sec - selNote.time_sec) <= 0.045)
            .map((o) => o.string)
        );

        (selNote.alternatives || []).forEach((alt) => {
          if (occupied.has(alt.string)) return;
          const gy = staffTop + (alt.string - 1) * stringGap;
          ctx.fillStyle = "rgba(56, 189, 248, 0.17)";
          ctx.beginPath();
          ctx.arc(gx, gy, 14, 0, Math.PI * 2);
          ctx.fill();

          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 1.8;
          ctx.setLineDash([3, 2]);
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.fillStyle = "#38bdf8";
          ctx.font = "700 13px sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(String(alt.fret), gx, gy + 0.5);
          ctx.textBaseline = "alphabetic";

          this.hitTargets.push({
            kind: "ghost",
            note: selNote,
            string: alt.string,
            fret: alt.fret,
            x: gx,
            y: gy,
            r: 17,
          });
        });
      }
    }

    // Sustain Bars, Technique Curves & Circular Fret Badges
    const nowMs = performance.now();
    notes.forEach((n, idx) => {
      const nx = timeToX(n.time_sec);
      const endX = timeToX(n.time_sec + Math.max(0.12, n.duration_sec));
      if (endX < leftGutter - 30 || nx > w + 30) return;

      let drawS = n.string;
      if (this.slideAnim && this.slideAnim.noteId === n.id) {
        const p = Math.min(1, (nowMs - this.slideAnim.startMs) / 190);
        if (p < 1) {
          drawS = this.slideAnim.fromS + (this.slideAnim.toS - this.slideAnim.fromS) * (1 - Math.pow(1 - p, 3));
          requestAnimationFrame(() => this.drawHorizontalCanvas());
        } else {
          this.slideAnim = null;
        }
      }

      const ny = staffTop + (drawS - 1) * stringGap;
      const col = FINGER_COLORS[n.finger || 0] || "#38bdf8";
      const isSel = n.id === this.selectedNoteId;
      const age = this.currentTime - n.time_sec;
      const isHit = age >= -0.03 && age < 0.30;
      const isPast = this.currentTime > n.time_sec + n.duration_sec && !isSel;

      if (endX - nx > 18) {
        ctx.fillStyle = col;
        ctx.globalAlpha = isSel ? 0.42 : 0.20;
        ctx.beginPath();
        ctx.roundRect(nx, ny - 5.5, endX - nx, 11, 5.5);
        ctx.fill();
        ctx.globalAlpha = 1.0;
      }

      // Technique markings
      const techs = n.techniques || [];
      const nextSameStr = notes[idx + 1] && notes[idx + 1].string === n.string ? notes[idx + 1] : null;
      if (techs.includes("bend")) {
        ctx.strokeStyle = "#f472b6";
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.moveTo(nx + 14, ny);
        ctx.quadraticCurveTo(nx + (endX - nx) * 0.45, ny - 24, endX - 6, ny - 22);
        ctx.stroke();
        ctx.fillStyle = "#f472b6";
        ctx.font = "700 12px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(n.bend_semitones >= 1.0 ? "Bend Full" : "Bend ½", nx + 16, ny - 22);
      } else if (techs.includes("vibrato")) {
        ctx.strokeStyle = "#34d399";
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        for (let vx = nx + 16; vx < endX - 4; vx += 4) {
          const vy = ny - 16 + Math.sin((vx - nx) * 0.42) * 3;
          if (vx === nx + 16) ctx.moveTo(vx, vy);
          else ctx.lineTo(vx, vy);
        }
        ctx.stroke();
      } else if ((techs.includes("hammer_on") || techs.includes("pull_off")) && nextSameStr) {
        const nx2 = timeToX(nextSameStr.time_sec);
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(nx + 10, ny - 12);
        ctx.quadraticCurveTo((nx + nx2) / 2, ny - 28, nx2 - 10, ny - 12);
        ctx.stroke();
        ctx.fillStyle = "#38bdf8";
        ctx.font = "700 12px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(techs.includes("hammer_on") ? "h" : "p", (nx + nx2) / 2, ny - 24);
      } else if ((techs.includes("slide_up") || techs.includes("slide_down")) && nextSameStr) {
        const nx2 = timeToX(nextSameStr.time_sec);
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(nx + 13, ny + 4);
        ctx.lineTo(nx2 - 13, ny - 4);
        ctx.stroke();
        ctx.fillStyle = "#38bdf8";
        ctx.font = "700 12px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("slide /", (nx + nx2) / 2, ny - 12);
      } else if (techs.includes("palm_mute")) {
        ctx.fillStyle = "#fbbf24";
        ctx.font = "700 11.5px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("P.M.", nx, ny - 18);
      }

      if (n.stroke === "down" || n.stroke === "up") {
        ctx.fillStyle = n.stroke === "down" ? "#38bdf8" : "#34d399";
        ctx.font = "700 14px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(n.stroke === "down" ? "↓" : "↑", nx, staffTop - 24);
      }

      if (isHit) {
        const p = Math.max(0, age / 0.30);
        ctx.strokeStyle = col;
        ctx.globalAlpha = 1 - p;
        ctx.lineWidth = 2.8;
        ctx.beginPath();
        ctx.arc(nx, ny, 15 + p * 17, 0, Math.PI * 2);
        ctx.stroke();
        ctx.globalAlpha = 1.0;
      }

      const r = isSel ? 15.5 : 13.5;
      ctx.fillStyle = isPast ? "#1e293b" : col;
      ctx.beginPath();
      ctx.arc(nx, ny, r, 0, Math.PI * 2);
      ctx.fill();

      if (isSel) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2.8;
        ctx.stroke();
      } else if (n.is_inferred) {
        ctx.strokeStyle = "#f59e0b";
        ctx.lineWidth = 2.4;
        ctx.stroke();
      }

      ctx.fillStyle = isPast ? "#8ea0bc" : "#07101d";
      ctx.font = "700 13px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const lbl = techs.includes("dead_note") ? "X" : String(n.fret);
      ctx.fillText(lbl, nx, ny + 0.5);
      ctx.textBaseline = "alphabetic";

      this.hitTargets.push({ kind: "note", note: n, x: nx, y: ny, r: 18 });
    });

    // Glowing Playhead Line
    const grad = ctx.createLinearGradient(playheadX - 20, 0, playheadX + 8, 0);
    grad.addColorStop(0, "rgba(56, 189, 248, 0)");
    grad.addColorStop(0.75, "rgba(56, 189, 248, 0.22)");
    grad.addColorStop(1, "rgba(56, 189, 248, 0)");
    ctx.fillStyle = grad;
    ctx.fillRect(playheadX - 20, 42, 28, h - 50);

    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.8;
    ctx.beginPath();
    ctx.moveTo(playheadX, 42);
    ctx.lineTo(playheadX, h - 10);
    ctx.stroke();

    ctx.restore();

    // Fixed Left String Labels Gutter
    ctx.fillStyle = "#0e1523";
    ctx.fillRect(0, 0, leftGutter - 4, h);
    ctx.strokeStyle = "rgba(142, 160, 188, 0.3)";
    ctx.beginPath();
    ctx.moveTo(leftGutter - 4, 0);
    ctx.lineTo(leftGutter - 4, h);
    ctx.stroke();

    ctx.fillStyle = "#8ea0bc";
    ctx.font = "700 13px monospace";
    ctx.textAlign = "center";
    for (let s = 1; s <= 6; s++) {
      ctx.fillText(STRING_LABELS[s - 1], (leftGutter - 4) / 2, staffTop + (s - 1) * stringGap + 4);
    }
  }
}
