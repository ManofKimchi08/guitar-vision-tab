const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

const GUITAR_SUMMARY = {
  auto: "자동(통/일렉)",
  acoustic: "통기타",
  electric_clean: "일렉(클린)",
  electric_high_gain: "일렉(하이게인)",
};

const TUNING_PRESET_MIDI = {
  standard: [40, 45, 50, 55, 59, 64],
  drop_d: [38, 45, 50, 55, 59, 64],
  half_step_down: [39, 44, 49, 54, 58, 63],
  full_step_down: [38, 43, 48, 53, 57, 62],
  drop_c: [36, 43, 48, 53, 57, 62],
  dadgad: [38, 45, 50, 55, 57, 62],
  open_d: [38, 45, 50, 54, 57, 62],
  open_g: [38, 43, 50, 55, 59, 62],
  facgce: [41, 45, 48, 55, 60, 64],
};

const TUNING_SUMMARY = {
  auto: "자동 튜닝",
  standard: "Standard",
  drop_d: "Drop D",
  half_step_down: "Eb",
  full_step_down: "D Standard",
  drop_c: "Drop C",
  dadgad: "DADGAD",
  open_d: "Open D",
  open_g: "Open G",
  facgce: "FACGCE",
  custom: "커스텀",
};

const STRING_LABELS = ["6번줄(저)", "5번줄", "4번줄", "3번줄", "2번줄", "1번줄(고)"];
const STRING_MIDI_RANGES = [
  [31, 46], // String 6: G1..Bb2
  [36, 51], // String 5: C2..Eb3
  [41, 56], // String 4: F2..G#3
  [46, 61], // String 3: Bb2..C#4
  [50, 65], // String 2: D3..F4
  [55, 70], // String 1: G3..Bb4
];

function midiToSpn(midi) {
  const n = NOTE_NAMES[((midi % 12) + 12) % 12];
  const oct = Math.floor(midi / 12) - 1;
  return `${n}${oct}`;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

const DEFAULT_SETTINGS = {
  guitar_type: "auto",
  tuning: "auto",
  custom_tuning_midi: [40, 45, 50, 55, 59, 64],
  capo: 0,
  device_mode: "auto",
  left_handed: false,
  use_demucs: false,
  neck_wood: "ebony",
};

export class SettingsManager {
  constructor(modalRoot, summaryEl, callbacks = {}) {
    this.modalRoot = modalRoot;
    this.summaryEl = summaryEl;
    this.callbacks = callbacks;
    this.deviceModes = [];
    this.settings = { ...DEFAULT_SETTINGS, custom_tuning_midi: [...DEFAULT_SETTINGS.custom_tuning_midi] };
    this._updateSummaryBadge();
  }

  setDeviceModes(modes) {
    this.deviceModes = modes || [];
  }

  getOptions() {
    return {
      guitar_type: this.settings.guitar_type,
      tuning: this.settings.tuning,
      custom_tuning_midi:
        this.settings.tuning === "custom" ? [...this.settings.custom_tuning_midi] : null,
      capo: this.settings.capo,
      device_mode: this.settings.device_mode,
      left_handed: this.settings.left_handed,
      use_demucs: this.settings.use_demucs,
    };
  }

  getDisplayOptions() {
    return {
      neck_wood: this.settings.neck_wood === "maple" ? "maple" : "ebony",
      left_handed: Boolean(this.settings.left_handed),
    };
  }

  setNeckWood(wood) {
    this.settings.neck_wood = wood === "maple" ? "maple" : "ebony";
  }

  setBackingRecommended(flag) {
    this.settings.use_demucs = Boolean(flag);
    this._updateSummaryBadge();
  }

  _updateSummaryBadge() {
    if (!this.summaryEl) return;
    const g = GUITAR_SUMMARY[this.settings.guitar_type] || "자동";
    let t = TUNING_SUMMARY[this.settings.tuning] || "자동 튜닝";
    if (this.settings.tuning === "custom" && Array.isArray(this.settings.custom_tuning_midi)) {
      t = this.settings.custom_tuning_midi.map((m) => NOTE_NAMES[m % 12]).join("");
    }
    const capoTxt = this.settings.capo > 0 ? ` · Capo ${this.settings.capo}` : "";
    const demucsTxt = this.settings.use_demucs ? " · Demucs" : "";
    this.summaryEl.textContent = `${g} · ${t}${capoTxt}${demucsTxt}`;
  }

  _renderCustomTuningGridHtml(midiList) {
    return STRING_LABELS.map((lbl, idx) => {
      const [lo, hi] = STRING_MIDI_RANGES[idx];
      const cur = midiList[idx] ?? DEFAULT_SETTINGS.custom_tuning_midi[idx];
      const opts = [];
      for (let m = lo; m <= hi; m++) {
        opts.push(`<option value="${m}" ${m === cur ? "selected" : ""}>${midiToSpn(m)}</option>`);
      }
      return `
        <div class="custom-string-cell">
          <span>${lbl}</span>
          <select class="custom-string-sel" data-str-idx="${idx}">${opts.join("")}</select>
        </div>
      `;
    }).join("");
  }

  open(hasActiveSession = false) {
    const modeOptions = (this.deviceModes.length
      ? this.deviceModes
      : [
          { id: "auto", label: "자동 감지 (권장)" },
          { id: "gpu", label: "GPU 가속 우선" },
          { id: "cpu", label: "CPU 전용 모드" },
        ]
    )
      .map(
        (m) =>
          `<option value="${escapeHtml(m.id)}" ${this.settings.device_mode === m.id ? "selected" : ""}>${escapeHtml(m.label)}</option>`
      )
      .join("");

    const isCustom = this.settings.tuning === "custom";
    const curCustomMidi = [...(this.settings.custom_tuning_midi || DEFAULT_SETTINGS.custom_tuning_midi)];

    this.modalRoot.innerHTML = `
      <div class="modal-card">
        <div class="pane-header" style="padding-bottom:10px;border-bottom:1px solid var(--border);">
          <div>
            <h3 style="margin:0;font-size:16px;">⚙ 채보 및 하드웨어 분석 설정</h3>
            <p style="margin:3px 0 0;font-size:12px;color:var(--muted);">
              기타 음색, 변칙/커스텀 튜닝, 카포, 연산 장치(GPU/CPU) 및 반주 분리 옵션을 관리합니다.
            </p>
          </div>
          <button class="btn btn-sm" id="set-btn-x">✕</button>
        </div>

        <div class="settings-grid">
          <div class="setting-field">
            <label for="set-guitar-type">기타 음색</label>
            <span class="field-desc">통기타 공명/스트로크 또는 일렉기타 배음 억제 필터 선택</span>
            <select id="set-guitar-type">
              <option value="auto" ${this.settings.guitar_type === "auto" ? "selected" : ""}>자동 감지 (통기타 / 일렉기타)</option>
              <option value="acoustic" ${this.settings.guitar_type === "acoustic" ? "selected" : ""}>통기타 (어쿠스틱)</option>
              <option value="electric_clean" ${this.settings.guitar_type === "electric_clean" ? "selected" : ""}>일렉기타 (클린 / 크런치)</option>
              <option value="electric_high_gain" ${this.settings.guitar_type === "electric_high_gain" ? "selected" : ""}>일렉기타 (하이게인 / 디스토션)</option>
            </select>
          </div>

          <div class="setting-field">
            <label for="set-device-mode">연산 장치 (GPU / CPU)</label>
            <span class="field-desc">CUDA / DirectML 외장 그래픽카드 가속 또는 CPU 전용 실행</span>
            <select id="set-device-mode">${modeOptions}</select>
          </div>

          <div class="setting-field setting-field-wide">
            <label for="set-tuning">기타 튜닝 (자동 역산 · 오픈/변칙 · 6줄 커스텀)</label>
            <span class="field-desc">자동 감지는 영상 속 손가락 위치와 오디오 음높이를 대조해 변칙 튜닝을 스스로 추정합니다.</span>
            <select id="set-tuning">
              <option value="auto" ${this.settings.tuning === "auto" ? "selected" : ""}>자동 감지 (영상 손위치 + 오디오 역산)</option>
              <option value="standard" ${this.settings.tuning === "standard" ? "selected" : ""}>Standard (E A D G B E)</option>
              <option value="drop_d" ${this.settings.tuning === "drop_d" ? "selected" : ""}>Drop D (D A D G B E)</option>
              <option value="half_step_down" ${this.settings.tuning === "half_step_down" ? "selected" : ""}>Half-Step Down (Eb Ab Db Gb Bb Eb)</option>
              <option value="full_step_down" ${this.settings.tuning === "full_step_down" ? "selected" : ""}>Full-Step Down (D G C F A D)</option>
              <option value="drop_c" ${this.settings.tuning === "drop_c" ? "selected" : ""}>Drop C (C G C F A D)</option>
              <option value="dadgad" ${this.settings.tuning === "dadgad" ? "selected" : ""}>DADGAD (D A D G A D)</option>
              <option value="open_d" ${this.settings.tuning === "open_d" ? "selected" : ""}>Open D (D A D F# A D)</option>
              <option value="open_g" ${this.settings.tuning === "open_g" ? "selected" : ""}>Open G (D G D G B D)</option>
              <option value="facgce" ${this.settings.tuning === "facgce" ? "selected" : ""}>FACGCE (F A C G C E)</option>
              <option value="custom" ${isCustom ? "selected" : ""}>직접 지정 (6줄 개별 커스텀 튜닝)</option>
            </select>
            <div id="custom-tuning-wrap" class="custom-tuning-grid ${isCustom ? "" : "hidden"}">
              ${this._renderCustomTuningGridHtml(curCustomMidi)}
            </div>
          </div>

          <div class="setting-field">
            <label for="set-capo">카포 (Capo) 위치</label>
            <span class="field-desc">0이면 노카포, 1~12프렛 장착 시 상대 프렛 반영</span>
            <input type="number" id="set-capo" min="0" max="12" value="${this.settings.capo}" />
          </div>

          <div class="setting-field">
            <div class="setting-toggle-row">
              <label for="set-left-handed">왼손잡이 연주 모드</label>
              <input type="checkbox" id="set-left-handed" ${this.settings.left_handed ? "checked" : ""} />
            </div>
            <span class="field-desc">넥이 오른쪽을 향하는 왼손잡이 기타리스트 영상일 때 활성화</span>
          </div>

          <div class="setting-field">
            <div class="setting-toggle-row">
              <label for="set-demucs">Demucs 반주 분리</label>
              <input type="checkbox" id="set-demucs" ${this.settings.use_demucs ? "checked" : ""} />
            </div>
            <span class="field-desc">드럼·베이스·보컬이 섞인 커버 영상에서 기타 소리만 추출</span>
          </div>

          <div class="setting-field">
            <label for="set-neck-wood">3D 지판 목재 테마</label>
            <span class="field-desc">3D 손·지판 화면에 적용할 기본 지판 재질</span>
            <select id="set-neck-wood">
              <option value="ebony" ${this.settings.neck_wood !== "maple" ? "selected" : ""}>Ebony (다크 에보니)</option>
              <option value="maple" ${this.settings.neck_wood === "maple" ? "selected" : ""}>Maple (밝은 메이플)</option>
            </select>
          </div>
        </div>

        <div class="modal-actions">
          <button class="btn btn-sm" id="set-btn-reset" style="margin-right:auto;">기본값 복원</button>
          <button class="btn" id="set-btn-save">저장 후 닫기</button>
          ${
            hasActiveSession
              ? `<button class="btn btn-primary" id="set-btn-reanalyze">설정 저장 및 현재 영상 재분석</button>`
              : ""
          }
        </div>
      </div>
    `;

    this.modalRoot.classList.remove("hidden");

    const tuningSel = this.modalRoot.querySelector("#set-tuning");
    const customWrap = this.modalRoot.querySelector("#custom-tuning-wrap");
    let lastPreset = TUNING_PRESET_MIDI[this.settings.tuning] ? this.settings.tuning : "standard";

    tuningSel.addEventListener("change", () => {
      const val = tuningSel.value;
      if (val === "custom") {
        const baseMidi = TUNING_PRESET_MIDI[lastPreset] || curCustomMidi;
        customWrap.innerHTML = this._renderCustomTuningGridHtml(baseMidi);
        customWrap.classList.remove("hidden");
      } else {
        if (TUNING_PRESET_MIDI[val]) lastPreset = val;
        customWrap.classList.add("hidden");
      }
    });

    const readCustomMidi = () => {
      const sels = Array.from(this.modalRoot.querySelectorAll(".custom-string-sel"));
      if (sels.length !== 6) return [...DEFAULT_SETTINGS.custom_tuning_midi];
      return sels.map((el) => parseInt(el.value, 10));
    };

    const readForm = () => ({
      guitar_type: this.modalRoot.querySelector("#set-guitar-type").value,
      tuning: tuningSel.value,
      custom_tuning_midi:
        tuningSel.value === "custom" ? readCustomMidi() : [...this.settings.custom_tuning_midi],
      capo: Math.max(0, Math.min(12, parseInt(this.modalRoot.querySelector("#set-capo").value || "0", 10))),
      device_mode: this.modalRoot.querySelector("#set-device-mode").value,
      left_handed: this.modalRoot.querySelector("#set-left-handed").checked,
      use_demucs: this.modalRoot.querySelector("#set-demucs").checked,
      neck_wood: this.modalRoot.querySelector("#set-neck-wood").value === "maple" ? "maple" : "ebony",
    });

    const close = () => this.modalRoot.classList.add("hidden");

    this.modalRoot.querySelector("#set-btn-x").addEventListener("click", close);
    this.modalRoot.onclick = (e) => {
      if (e.target === this.modalRoot) close();
    };

    this.modalRoot.querySelector("#set-btn-reset").addEventListener("click", () => {
      this.settings = { ...DEFAULT_SETTINGS, custom_tuning_midi: [...DEFAULT_SETTINGS.custom_tuning_midi] };
      this._updateSummaryBadge();
      this.open(hasActiveSession);
    });

    this.modalRoot.querySelector("#set-btn-save").addEventListener("click", () => {
      this.settings = readForm();
      this._updateSummaryBadge();
      this.callbacks.onSave?.(this.getOptions(), false);
      close();
    });

    const reBtn = this.modalRoot.querySelector("#set-btn-reanalyze");
    if (reBtn) {
      reBtn.addEventListener("click", () => {
        this.settings = readForm();
        this._updateSummaryBadge();
        close();
        this.callbacks.onSave?.(this.getOptions(), true);
      });
    }
  }
}
