function parseTimeInput(raw) {
  const s = (raw || "").trim().toLowerCase();
  if (!s) return null;
  if (/^\d+(?:\.\d+)?$/.test(s)) return parseFloat(s);
  const yt = s.match(/^(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?$/);
  if (yt && (yt[1] || yt[2] || yt[3])) {
    return (
      parseFloat(yt[1] || "0") * 3600 +
      parseFloat(yt[2] || "0") * 60 +
      parseFloat(yt[3] || "0")
    );
  }
  const parts = s.split(":");
  if ((parts.length === 2 || parts.length === 3) && parts.every((p) => /^\d+(?:\.\d+)?$/.test(p))) {
    const nums = parts.map(Number);
    if (nums.length === 2 && nums[1] < 60) return nums[0] * 60 + nums[1];
    if (nums.length === 3 && nums[1] < 60 && nums[2] < 60) {
      return nums[0] * 3600 + nums[1] * 60 + nums[2];
    }
  }
  return NaN;
}

function formatSecToMmss(sec) {
  const total = Math.max(0, Math.floor(sec));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

export function renderSourceInput(root, handlers) {
  root.innerHTML = `
    <div class="source-row">
      <div class="source-left">
        <input type="file" id="video-file-input" accept="video/*" class="hidden" />
        <button class="btn btn-primary" id="btn-upload-video">📁 내 동영상 불러오기</button>

        <div class="yt-group">
          <input type="text" id="youtube-url-input" placeholder="유튜브 링크 (https://youtu.be/...)" />
          <input type="text" id="youtube-start-input" class="time-input" placeholder="시작 0:30" title="시작 시간 (비워두면 0:00부터)" />
          <span class="range-sep">~</span>
          <input type="text" id="youtube-end-input" class="time-input" placeholder="종료 1:45" title="종료 시간 (비워두면 영상 끝까지)" />
          <button class="btn" id="btn-load-youtube">유튜브 구간 분석</button>
        </div>
      </div>

      <div class="source-right">
        <button class="btn btn-sm" id="btn-demo-full" title="지판과 양손이 모두 보이는 데모 영상">샘플: 선명</button>
        <button class="btn btn-sm btn-amber" id="btn-demo-partial" title="오른손 미노출 및 컷 전환 경고·유추 데모 영상">샘플: 일부 미노출</button>
      </div>
    </div>
  `;

  const fileInput = root.querySelector("#video-file-input");
  const uploadBtn = root.querySelector("#btn-upload-video");
  const ytInput = root.querySelector("#youtube-url-input");
  const ytStartInput = root.querySelector("#youtube-start-input");
  const ytEndInput = root.querySelector("#youtube-end-input");
  const ytBtn = root.querySelector("#btn-load-youtube");
  const demoFullBtn = root.querySelector("#btn-demo-full");
  const demoPartialBtn = root.querySelector("#btn-demo-partial");

  uploadBtn.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      handlers.onUpload(fileInput.files[0]);
      fileInput.value = "";
    }
  });

  const autofillTimestampFromUrl = () => {
    if (ytStartInput.value.trim()) return;
    const m = ytInput.value.match(/[?&#](?:t|start)=([0-9hms]+)/i);
    if (!m) return;
    const sec = parseTimeInput(m[1]);
    if (sec !== null && !Number.isNaN(sec) && sec > 0) {
      ytStartInput.value = formatSecToMmss(sec);
    }
  };
  ytInput.addEventListener("change", autofillTimestampFromUrl);
  ytInput.addEventListener("paste", () => setTimeout(autofillTimestampFromUrl, 0));

  ytBtn.addEventListener("click", () => {
    const url = ytInput.value.trim();
    if (!url) {
      alert("유튜브 링크를 입력해 주세요.");
      return;
    }
    const startRaw = ytStartInput.value.trim();
    const endRaw = ytEndInput.value.trim();
    const startSec = parseTimeInput(startRaw);
    const endSec = parseTimeInput(endRaw);
    if (Number.isNaN(startSec) || Number.isNaN(endSec)) {
      alert("시간 형식은 '분:초'(예: 0:30), '시:분:초'(예: 0:01:15) 또는 초 단위 숫자로 입력해 주세요.");
      return;
    }
    if (startSec !== null && endSec !== null) {
      if (endSec <= startSec) {
        alert("종료 시간은 시작 시간보다 커야 합니다.");
        return;
      }
      if (endSec - startSec < 1.0) {
        alert("최소 1초 이상의 구간을 설정해 주세요.");
        return;
      }
    }
    handlers.onYoutube({
      url,
      start_time: startRaw || null,
      end_time: endRaw || null,
    });
  });

  demoFullBtn.addEventListener("click", () => handlers.onDemo("full"));
  demoPartialBtn.addEventListener("click", () => handlers.onDemo("partial_missing_rh"));
}
