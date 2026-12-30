import { Fretboard3DHandGL, resolveHandFrameData } from "./Fretboard3DHand.js?v=3.0";

const FINGER_COLORS = {
  0: "#94a3b8",
  1: "#38bdf8",
  2: "#34d399",
  3: "#fbbf24",
  4: "#f472b6",
};

export class MiniFretboardCard {
  constructor(root, callbacks = {}) {
    this.root = root;
    this.callbacks = callbacks;
    this.result = null;
    this.notes = [];
    this.chords = [];
    this.selectedNote = null;
    this.currentTime = 0;
    this.isPlaying = false;
    this.collapsed = false;
    this.mode = "3d"; // "3d" | "2d"

    this.root.innerHTML = `
      <div class="pane-header">
        <div class="pane-title">
          <span>운지 위치 보조 지판</span>
          <span id="live-chord-pill" class="badge badge-sky">-</span>
        </div>
        <div class="input-group">
          <div class="seg-group mini-mode-seg" role="tablist">
            <button type="button" class="seg-btn active" id="mini-mode-3d">3D 손</button>
            <button type="button" class="seg-btn" id="mini-mode-2d">2D 미니</button>
          </div>
          <button type="button" class="btn btn-xs btn-sky-soft" id="btn-expand-3d" title="좌측 대형 영역을 3D 손·지판 / 악보 보기로 전환">⤢ 3D 크게</button>
          <button type="button" class="btn btn-xs" id="btn-toggle-minifret">숨기기 ▲</button>
        </div>
      </div>

      <div id="minifret-body" style="display:flex;flex-direction:column;gap:8px;">
        <div id="mini-3d-wrap" class="mini-3d-wrap">
          <canvas id="mini-fb3d-gl" class="gvt-gl-stage"></canvas>
          <canvas id="mini-fb3d-hud" class="gvt-hud-layer"></canvas>
          <div class="mini-cam-bar">
            <button type="button" class="mini-cam-chip" data-mini-cam="player">연주자 26°</button>
            <button type="button" class="mini-cam-chip active" data-mini-cam="studio">Studio 40°</button>
            <button type="button" class="mini-cam-chip" data-mini-cam="deep">측면 56°</button>
          </div>
          <div class="mini-3d-hint">독립 드래그 회전 · 휠 줌</div>
        </div>

        <div id="mini-2d-wrap" class="hidden">
          <canvas id="mini-fret-canvas"></canvas>
        </div>

        <div class="minifret-legend">
          <div class="legend-dots">
            <span class="legend-dot"><i style="background:#38bdf8"></i>1 검지</span>
            <span class="legend-dot"><i style="background:#34d399"></i>2 중지</span>
            <span class="legend-dot"><i style="background:#fbbf24"></i>3 약지</span>
            <span class="legend-dot"><i style="background:#f472b6"></i>4 소지</span>
          </div>
          <span id="minifret-range-label">포지션 1~4F</span>
        </div>
      </div>
    `;

    this.mini3DWrap = this.root.querySelector("#mini-3d-wrap");
    this.mini2DWrap = this.root.querySelector("#mini-2d-wrap");
    this.canvas = this.root.querySelector("#mini-fret-canvas");
    this.ctx = this.canvas.getContext("2d");
    this.chordPill = this.root.querySelector("#live-chord-pill");
    this.rangeLabel = this.root.querySelector("#minifret-range-label");
    this.expandBtn = this.root.querySelector("#btn-expand-3d");

    this.mini3D = new Fretboard3DHandGL(
      this.root.querySelector("#mini-fb3d-gl"),
      this.root.querySelector("#mini-fb3d-hud"),
      {
        tiltDeg: 40,
        yawDeg: -10,
        zoom: 1.50,
        compact: true,
        hudMode: "compact",
        wood: "ebony",
      }
    );

    if (!this.mini3D.ready) {
      this._setMode("2d");
    }

    this.root.querySelector("#mini-mode-3d").addEventListener("click", () => this._setMode("3d"));
    this.root.querySelector("#mini-mode-2d").addEventListener("click", () => this._setMode("2d"));

    this.expandBtn.addEventListener("click", () => {
      this.callbacks.onToggleExpand3D?.();
    });

    this.root.querySelectorAll(".mini-cam-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.root.querySelectorAll(".mini-cam-chip").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.mini3D?.setCameraPreset(btn.getAttribute("data-mini-cam"));
      });
    });

    const toggleBtn = this.root.querySelector("#btn-toggle-minifret");
    const bodyEl = this.root.querySelector("#minifret-body");
    toggleBtn.addEventListener("click", () => {
      this.collapsed = !this.collapsed;
      bodyEl.classList.toggle("hidden", this.collapsed);
      toggleBtn.textContent = this.collapsed ? "펼치기 ▼" : "숨기기 ▲";
      if (!this.collapsed) this.resize();
    });

    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(this.root);
    this.resize();
  }

  _setMode(mode) {
    this.mode = mode === "2d" || !this.mini3D?.ready ? "2d" : "3d";
    this.root.querySelector("#mini-mode-3d").classList.toggle("active", this.mode === "3d");
    this.root.querySelector("#mini-mode-2d").classList.toggle("active", this.mode === "2d");
    this.mini3DWrap.classList.toggle("hidden", this.mode !== "3d");
    this.mini2DWrap.classList.toggle("hidden", this.mode !== "2d");
    this.resize();
  }

  setMainViewMode(viewMode) {
    if (!this.expandBtn) return;
    this.expandBtn.textContent = viewMode === "3d" ? "⤢ 악보 크게" : "⤢ 3D 크게";
  }

  setWoodTheme(wood) {
    const clean = wood === "maple" ? "maple" : "ebony";
    if (this.mini3D) this.mini3D.wood = clean;
    this.draw();
  }

  setLeftHanded(flag) {
    if (!this.mini3D) return;
    const nextLeft = Boolean(flag);
    if (this.mini3D.leftHand !== nextLeft) {
      this.mini3D.leftHand = nextLeft;
      this.mini3D.yawDeg = Math.abs(this.mini3D.yawDeg) * (nextLeft ? 1 : -1);
      this.mini3D._staticKey = "";
    }
    this.draw();
  }

  setResult(result) {
    this.result = result || null;
    this.notes = (result && result.notes) || [];
    this.chords = (result && result.chords_timeline) || [];
    if (this.mini3D && result) {
      const maxFret = this.notes.reduce((mx, n) => Math.max(mx, n.fret || 0), 15);
      this.mini3D.setMaxFrets(Math.max(17, Math.min(24, maxFret + 1)));
      this.setLeftHanded(result.left_handed);
    }
    this.draw();
  }

  setSelectedNote(note) {
    this.selectedNote = note || null;
    this.draw();
  }

  updateTime(tSec, isPlaying = false) {
    this.currentTime = tSec || 0;
    this.isPlaying = Boolean(isPlaying);
    this.draw();
  }

  resize() {
    if (this.collapsed) return;
    if (this.mode === "2d") {
      const rect = this.canvas.getBoundingClientRect();
      const w = Math.max(200, Math.floor(rect.width || 300));
      const h = 110;
      const dpr = window.devicePixelRatio || 1;
      this.canvas.width = Math.floor(w * dpr);
      this.canvas.height = Math.floor(h * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this._logicalW = w;
      this._logicalH = h;
    }
    this.draw();
  }

  draw() {
    if (this.collapsed) return;
    const frame = resolveHandFrameData(this.result, this.currentTime, this.selectedNote, this.isPlaying);
    const displayNotes = frame.activeNotes || [];

    const activeChord = this.chords.find(
      (c) => this.currentTime >= c.time_sec && this.currentTime <= c.time_sec + Math.max(0.4, c.duration_sec)
    );
    const chordTxt =
      (activeChord && activeChord.chord_name) ||
      displayNotes.find((n) => n.chord_name)?.chord_name ||
      (displayNotes[0] ? displayNotes[0].note_name : "-");
    this.chordPill.textContent = chordTxt;

    if (this.mode === "3d" && this.mini3D?.ready) {
      const info = this.mini3D.render(frame) || { minDispF: 1, maxDispF: 4 };
      this.rangeLabel.textContent = `포지션 ${info.minDispF}~${info.maxDispF}F`;
      return;
    }

    // Classic 2D Mini Fretboard Canvas
    const w = this._logicalW || 300;
    const h = this._logicalH || 110;
    const ctx = this.ctx;

    const maxFretNeeded = displayNotes.reduce((mx, n) => Math.max(mx, n.fret || 0), 12);
    const maxFrets = Math.max(12, Math.min(24, maxFretNeeded + 1));
    this.rangeLabel.textContent = `0~${maxFrets} 프렛 미러링`;

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#0a0f1a";
    ctx.fillRect(0, 0, w, h);

    const fL = 26;
    const fR = w - 14;
    const fT = 16;
    const fB = h - 22;

    ctx.strokeStyle = "#e5ecf6";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(fL, fT);
    ctx.lineTo(fL, fB);
    ctx.stroke();

    for (let f = 1; f <= maxFrets; f++) {
      const fx = fL + (f / maxFrets) * (fR - fL);
      ctx.strokeStyle = "rgba(142, 160, 188, 0.32)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(fx, fT);
      ctx.lineTo(fx, fB);
      ctx.stroke();

      if ([3, 5, 7, 9, 12, 15, 17, 19, 21, 24].includes(f)) {
        const midX = fL + ((f - 0.5) / maxFrets) * (fR - fL);
        ctx.fillStyle = "#8ea0bc";
        ctx.font = "600 11px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(String(f), midX, h - 5);
      }
    }

    for (let s = 1; s <= 6; s++) {
      const sy = fT + ((s - 1) / 5) * (fB - fT);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.40)";
      ctx.lineWidth = 0.9 + (s - 1) * 0.18;
      ctx.beginPath();
      ctx.moveTo(fL, sy);
      ctx.lineTo(fR, sy);
      ctx.stroke();
    }

    displayNotes.forEach((n) => {
      const sy = fT + ((n.string - 1) / 5) * (fB - fT);
      const fx = n.fret === 0 ? fL - 9 : fL + ((n.fret - 0.5) / maxFrets) * (fR - fL);
      const col = FINGER_COLORS[n.finger || 0] || "#38bdf8";

      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(fx, sy, 7.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = "#07101d";
      ctx.font = "800 11px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(n.fret === 0 ? "0" : String(n.finger || n.fret), fx, sy + 0.5);
      ctx.textBaseline = "alphabetic";
    });
  }
}
