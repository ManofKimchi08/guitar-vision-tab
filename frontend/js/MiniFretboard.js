const FINGER_COLORS = {
  0: "#94a3b8",
  1: "#38bdf8",
  2: "#34d399",
  3: "#fbbf24",
  4: "#f472b6",
};

export class MiniFretboardCard {
  constructor(root) {
    this.root = root;
    this.notes = [];
    this.chords = [];
    this.selectedNote = null;
    this.currentTime = 0;
    this.collapsed = false;

    this.root.innerHTML = `
      <div class="pane-header">
        <div class="pane-title">
          <span>운지 위치 보조 지판 (GUI)</span>
          <span id="live-chord-pill" class="badge badge-sky">-</span>
        </div>
        <button class="btn btn-xs" id="btn-toggle-minifret">숨기기 ▲</button>
      </div>

      <div id="minifret-body" style="display:flex;flex-direction:column;gap:8px;">
        <canvas id="mini-fret-canvas"></canvas>
        <div class="minifret-legend">
          <div class="legend-dots">
            <span class="legend-dot"><i style="background:#38bdf8"></i>1 검지</span>
            <span class="legend-dot"><i style="background:#34d399"></i>2 중지</span>
            <span class="legend-dot"><i style="background:#fbbf24"></i>3 약지</span>
            <span class="legend-dot"><i style="background:#f472b6"></i>4 소지</span>
          </div>
          <span id="minifret-range-label">0~12 프렛 미러링</span>
        </div>
      </div>
    `;

    this.canvas = this.root.querySelector("#mini-fret-canvas");
    this.ctx = this.canvas.getContext("2d");
    this.chordPill = this.root.querySelector("#live-chord-pill");
    this.rangeLabel = this.root.querySelector("#minifret-range-label");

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

  setResult(result) {
    this.notes = (result && result.notes) || [];
    this.chords = (result && result.chords_timeline) || [];
    this.draw();
  }

  setSelectedNote(note) {
    this.selectedNote = note || null;
    this.draw();
  }

  updateTime(tSec) {
    this.currentTime = tSec || 0;
    this.draw();
  }

  resize() {
    if (this.collapsed) return;
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(200, Math.floor(rect.width || 300));
    const h = 110;
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.floor(w * dpr);
    this.canvas.height = Math.floor(h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this._logicalW = w;
    this._logicalH = h;
    this.draw();
  }

  draw() {
    if (this.collapsed) return;
    const w = this._logicalW || 300;
    const h = this._logicalH || 110;
    const ctx = this.ctx;

    // Active sounding notes around currentTime, or selected note fallback
    const active = this.notes.filter(
      (n) => this.currentTime >= n.time_sec - 0.03 && this.currentTime <= n.time_sec + Math.max(0.18, n.duration_sec)
    );
    const displayNotes = active.length ? active : (this.selectedNote ? [this.selectedNote] : []);

    const activeChord = this.chords.find(
      (c) => this.currentTime >= c.time_sec && this.currentTime <= c.time_sec + Math.max(0.4, c.duration_sec)
    );
    const chordTxt =
      (activeChord && activeChord.chord_name) ||
      (displayNotes.find((n) => n.chord_name)?.chord_name) ||
      (displayNotes[0] ? displayNotes[0].note_name : "-");
    this.chordPill.textContent = chordTxt;

    const maxFretNeeded = displayNotes.reduce((mx, n) => Math.max(mx, n.fret || 0), 12);
    const maxFrets = Math.max(12, Math.min(22, maxFretNeeded + 1));
    this.rangeLabel.textContent = `0~${maxFrets} 프렛 미러링`;

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#0a0f1a";
    ctx.fillRect(0, 0, w, h);

    const fL = 26;
    const fR = w - 14;
    const fT = 16;
    const fB = h - 22;

    // Nut line
    ctx.strokeStyle = "#e5ecf6";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(fL, fT);
    ctx.lineTo(fL, fB);
    ctx.stroke();

    // Fret wires & fret markers
    for (let f = 1; f <= maxFrets; f++) {
      const fx = fL + (f / maxFrets) * (fR - fL);
      ctx.strokeStyle = "rgba(142, 160, 188, 0.32)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(fx, fT);
      ctx.lineTo(fx, fB);
      ctx.stroke();

      if ([3, 5, 7, 9, 12, 15, 17, 19].includes(f)) {
        const midX = fL + ((f - 0.5) / maxFrets) * (fR - fL);
        ctx.fillStyle = "#8ea0bc";
        ctx.font = "600 11px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(String(f), midX, h - 5);
      }
    }

    // 6 strings (1=top, 6=bottom)
    for (let s = 1; s <= 6; s++) {
      const sy = fT + ((s - 1) / 5) * (fB - fT);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.40)";
      ctx.lineWidth = 0.9 + (s - 1) * 0.18;
      ctx.beginPath();
      ctx.moveTo(fL, sy);
      ctx.lineTo(fR, sy);
      ctx.stroke();
    }

    // Active fretting dots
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
