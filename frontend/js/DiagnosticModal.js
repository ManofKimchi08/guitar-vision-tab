const VIS_LABELS = {
  full: "지판 전체 선명",
  partial: "일부 프렛만 노출",
  none: "지판 식별 불가",
};

const GUITAR_LABELS = {
  acoustic: "통기타(어쿠스틱)",
  electric_clean: "일렉기타(클린)",
  electric_high_gain: "일렉기타(하이게인)",
};

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function showDiagnosticModal(root, report, actions) {
  const warnHtml = (report.warnings || [])
    .map(
      (w) => `
      <div class="warn-item">
        <h4>⚠ ${escapeHtml(w.title)}</h4>
        <p>${escapeHtml(w.message)}</p>
        <p class="strat">↳ 대체 유추 방식: ${escapeHtml(w.fallback_strategy)}</p>
      </div>
    `
    )
    .join("");

  const previewHtml = report.preview_image_url
    ? `<img src="${report.preview_image_url}?t=${Date.now()}" alt="사전 진단 프레임" style="width:100%;max-height:200px;object-fit:contain;border-radius:8px;background:#000;border:1px solid var(--border);margin-bottom:10px;" />`
    : "";

  root.innerHTML = `
    <div class="modal-card">
      <div class="pane-header" style="margin-bottom:8px;">
        <h3 style="margin:0;color:#fcd34d;">영상 가시성 사전 진단 결과 — 식별 주의 안내</h3>
        <span class="badge badge-warn">${report.warnings.length}건 감지됨</span>
      </div>
      <p style="margin:0 0 10px;font-size:13px;color:var(--muted);">
        본격적인 채보를 시작하기 전 영상 샘플(${report.sampled_frames}프레임)을 스캔한 결과, 아래 항목에서 시각 정보 제한이 확인되었습니다.
        그대로 진행하시면 AI가 오디오·물리 규칙 기반 <strong>유추 모드</strong>로 빈 정보를 보완합니다.
      </p>

      ${previewHtml}

      <div class="diag-metrics">
        <div class="metric-box">지판 가시성<strong>${escapeHtml(VIS_LABELS[report.fretboard_visibility] || report.fretboard_visibility)}</strong></div>
        <div class="metric-box">왼손 검출률<strong>${Math.round(report.left_hand_detection_rate * 100)}%</strong></div>
        <div class="metric-box">오른손 검출률<strong>${Math.round(report.right_hand_detection_rate * 100)}%</strong></div>
        <div class="metric-box">감지된 음색<strong>${escapeHtml(GUITAR_LABELS[report.detected_guitar_type] || report.detected_guitar_type)}</strong></div>
        <div class="metric-box">추정 튜닝<strong>${escapeHtml(report.detected_tuning_label || "Standard")}</strong></div>
      </div>

      <div>${warnHtml}</div>

      <div class="modal-actions">
        <button class="btn" id="diag-btn-cancel">취소</button>
        <button class="btn" id="diag-btn-calibrate">첫 프레임에서 지판 4점 직접 지정</button>
        <button class="btn btn-primary" id="diag-btn-proceed">유추 모드로 분석 시작</button>
      </div>
    </div>
  `;

  root.classList.remove("hidden");

  root.querySelector("#diag-btn-cancel").addEventListener("click", () => {
    root.classList.add("hidden");
    actions.onCancel?.();
  });
  root.querySelector("#diag-btn-calibrate").addEventListener("click", () => {
    root.classList.add("hidden");
    actions.onCalibrate?.();
  });
  root.querySelector("#diag-btn-proceed").addEventListener("click", () => {
    root.classList.add("hidden");
    actions.onProceed?.();
  });
}
