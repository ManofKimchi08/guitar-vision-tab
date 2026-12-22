const SOURCE_BADGE = {
  audio_visual_fused: "오디오+비전",
  partial_fret_anchored: "부분지판 역산",
  missing_left_hand_ergonomic: "왼손 미노출 유추",
  missing_right_hand_microtiming: "오른손 발음시차 유추",
  audio_only_interpolated: "컷/비가시 보간",
  user_edited: "수동 수정됨",
};

export class NoteQuickEditor {
  constructor(root, callbacks) {
    this.root = root;
    this.callbacks = callbacks;
    this.result = null;
    this.selectedId = null;
    this.onlyInferred = false;

    this.root.innerHTML = `
      <div class="editor-header">
        <div class="pane-title">
          <span>음표별 운지·주법 빠른 편집기</span>
          <span id="inferred-summary-badge" class="badge badge-warn"></span>
        </div>
        <label style="font-size:12.5px;color:var(--muted);display:inline-flex;align-items:center;gap:6px;">
          <input type="checkbox" id="chk-only-inferred" />
          유추 구간만 모아보기
        </label>
      </div>
      <div id="note-chips" class="note-chips"></div>
      <div id="note-inspector" class="inspector-box">
        <span style="color:var(--muted);">위 음표 칩을 클릭하면 영상 위치로 이동하고 대체 줄·프렛으로 원클릭 교정할 수 있습니다.</span>
      </div>
    `;

    this.root.querySelector("#chk-only-inferred").addEventListener("change", (e) => {
      this.onlyInferred = e.target.checked;
      this.renderChips();
    });
  }

  setResult(result) {
    this.result = result;
    const badge = this.root.querySelector("#inferred-summary-badge");
    badge.textContent = `유추 음표 ${result.inferred_note_count} / ${result.total_note_count}`;
    this.renderChips();
    if (this.selectedId) {
      const n = (this.result.notes || []).find((x) => x.id === this.selectedId);
      if (n) this.renderInspector(n);
    }
  }

  renderChips() {
    const box = this.root.querySelector("#note-chips");
    if (!this.result) return;
    const notes = this.onlyInferred
      ? this.result.notes.filter((n) => n.is_inferred)
      : this.result.notes;

    if (!notes.length) {
      box.innerHTML = `<span style="color:var(--muted);font-size:12.5px;">표시할 음표가 없습니다.</span>`;
      return;
    }

    box.innerHTML = notes
      .map((n) => {
        const cls = ["note-chip", n.is_inferred ? "inferred" : "", n.id === this.selectedId ? "active" : ""]
          .filter(Boolean)
          .join(" ");
        const arrow = n.stroke === "down" ? "↓" : n.stroke === "up" ? "↑" : "";
        const tech = n.techniques?.length ? ` [${n.techniques.join(",")}]` : "";
        return `
          <div class="${cls}" data-id="${n.id}" title="${SOURCE_BADGE[n.inference_source] || n.inference_source}">
            <strong>${n.chord_name ? n.chord_name + " · " : ""}${n.string}줄 ${n.fret}F ${arrow}</strong>
            <span style="color:var(--muted);font-size:11px;">${n.time_sec.toFixed(2)}s · ${n.note_name}${tech}</span>
          </div>
        `;
      })
      .join("");

    box.querySelectorAll(".note-chip").forEach((el) => {
      el.addEventListener("click", () => {
        const id = el.getAttribute("data-id");
        const note = this.result.notes.find((x) => x.id === id);
        if (!note) return;
        this.selectedId = id;
        this.renderChips();
        this.renderInspector(note);
        this.callbacks.onSelectNote?.(note);
      });
    });
  }

  renderInspector(note) {
    const insp = this.root.querySelector("#note-inspector");
    const altsHtml = (note.alternatives || [])
      .map(
        (alt) =>
          `<button class="btn btn-sm alt-btn" data-str="${alt.string}" data-fret="${alt.fret}">${alt.string}번줄 ${alt.fret}F</button>`
      )
      .join("");

    insp.innerHTML = `
      <div>
        <strong>선택된 음표:</strong> ${note.note_name} (${note.time_sec.toFixed(2)}초) ·
        현재 <span style="color:var(--accent);font-weight:700;">${note.string}번줄 ${note.fret}프렛</span>
        <span class="badge ${note.is_inferred ? "badge-warn" : "badge-ok"}" style="margin-left:6px;">
          ${SOURCE_BADGE[note.inference_source] || note.inference_source}
        </span>
      </div>
      <div class="input-group">
        <span style="font-size:12px;color:var(--muted);">동음 대체 포지션 원클릭 변경:</span>
        ${altsHtml || "<span style='font-size:12px;color:var(--muted);'>대체 포지션 없음</span>"}
        <button class="btn btn-sm" id="btn-toggle-stroke">스트로크 변경 (현재: ${note.stroke})</button>
      </div>
    `;

    insp.querySelectorAll(".alt-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const s = parseInt(btn.getAttribute("data-str"), 10);
        const f = parseInt(btn.getAttribute("data-fret"), 10);
        this.callbacks.onPatchNote?.(note.id, { string: s, fret: f });
      });
    });

    insp.querySelector("#btn-toggle-stroke").addEventListener("click", () => {
      const next = note.stroke === "down" ? "up" : note.stroke === "up" ? "none" : "down";
      this.callbacks.onPatchNote?.(note.id, { stroke: next });
    });
  }
}
