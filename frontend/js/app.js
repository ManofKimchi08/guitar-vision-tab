import { renderSourceInput } from "./SourceInput.js?v=3.0";
import { SettingsManager } from "./SettingsModal.js?v=3.0";
import { showDiagnosticModal } from "./DiagnosticModal.js?v=3.0";
import { SyncVideoPlayer } from "./SyncVideoPlayer.js?v=3.0";
import { SyncTabViewer } from "./SyncTabViewer.js?v=3.0";
import { MiniFretboardCard } from "./MiniFretboard.js?v=3.0";

const state = {
  sessionId: null,
  preflight: null,
  result: null,
  manualQuad: null,
  manualQuadTimeSec: 0,
};

const progressPanel = document.getElementById("progress-panel");
const progressStage = document.getElementById("progress-stage");
const progressPercent = document.getElementById("progress-percent");
const progressFill = document.getElementById("progress-fill");
const welcomeCard = document.getElementById("welcome-card");
const workspace = document.getElementById("workspace");
const diagModalRoot = document.getElementById("diagnostic-modal-root");
const settingsModalRoot = document.getElementById("settings-modal-root");

function setProgress(show, stage = "", pct = 0) {
  if (!show) {
    progressPanel.classList.add("hidden");
    return;
  }
  progressPanel.classList.remove("hidden");
  progressStage.textContent = stage;
  progressPercent.textContent = `${pct}%`;
  progressFill.style.width = `${pct}%`;
}

async function refreshDevicePill(mode = "auto") {
  try {
    const res = await fetch(`/api/system/devices?mode=${encodeURIComponent(mode)}`);
    const data = await res.json();
    const sel = data.selected;
    document.getElementById("device-status-text").textContent =
      `${sel.active_backend.toUpperCase()} · ${sel.device_name}`;
    return data.modes || [];
  } catch {
    document.getElementById("device-status-text").textContent = "로컬 서버 연결됨";
    return [];
  }
}

const settingsManager = new SettingsManager(
  settingsModalRoot,
  document.getElementById("settings-summary-tag"),
  {
    async onSave(newSettings, shouldReanalyze) {
      const disp = settingsManager.getDisplayOptions();
      tabViewer.setWoodTheme(disp.neck_wood);
      tabViewer.setLeftHanded(disp.left_handed);
      miniFretboard.setWoodTheme(disp.neck_wood);
      miniFretboard.setLeftHanded(disp.left_handed);
      await refreshDevicePill(newSettings.device_mode);
      if (shouldReanalyze && state.sessionId) {
        await startTranscription();
      }
    },
  }
);

const miniFretboard = new MiniFretboardCard(document.getElementById("minifret-pane"), {
  onToggleExpand3D() {
    tabViewer.toggle3DView();
  },
});

const videoPlayer = new SyncVideoPlayer(document.getElementById("video-pane"), {
  onTimeUpdate(sec, isPlaying) {
    tabViewer.syncWithVideoTime(sec, isPlaying);
    miniFretboard.updateTime(sec, isPlaying);
  },
  onPlayState(isPlaying) {
    tabViewer.onVideoPlayState(isPlaying);
    miniFretboard.updateTime(tabViewer.currentTime, isPlaying);
  },
  onDurationReady(dur) {
    tabViewer.setDuration?.(dur);
  },
  onOpenDiagnostic() {
    if (!state.preflight) return;
    showDiagnosticModal(diagModalRoot, state.preflight, {
      onProceed: () => startTranscription(),
      onCalibrate: () => enterCalibrateWorkspace(),
    });
  },
  onApplyManualQuad(quad, anchorTimeSec = 0) {
    state.manualQuad = quad;
    state.manualQuadTimeSec = Number(anchorTimeSec || 0);
    startTranscription();
  },
});

const tabViewer = new SyncTabViewer(document.getElementById("tab-pane"), {
  onTogglePlay() {
    videoPlayer.togglePlay();
  },
  onSeekVideo(sec) {
    videoPlayer.seekTo(sec, false);
    const playing = !videoPlayer.isPaused();
    tabViewer.syncWithVideoTime(sec, playing);
    miniFretboard.updateTime(sec, playing);
  },
  onSpeedChange(rate) {
    videoPlayer.setPlaybackRate(rate);
  },
  onSelectNote(note) {
    miniFretboard.setSelectedNote(note);
  },
  onViewModeChange(mode) {
    miniFretboard.setMainViewMode(mode);
  },
  onWoodChange(wood) {
    miniFretboard.setWoodTheme(wood);
    settingsManager.setNeckWood(wood);
  },
  async onPatchNote(noteId, patch) {
    if (!state.sessionId) return;
    const resp = await fetch(`/api/result/${state.sessionId}/notes/${noteId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    if (!resp.ok) {
      alert("음표 수정 중 오류가 발생했습니다.");
      return;
    }
    state.result = await resp.json();
    const updatedNote = (state.result.notes || []).find((n) => n.id === noteId) || null;
    miniFretboard.setResult(state.result);
    miniFretboard.setSelectedNote(updatedNote);
    await tabViewer.loadResult(state.sessionId, state.result, true);
  },
});

function enterCalibrateWorkspace() {
  welcomeCard.classList.add("hidden");
  workspace.classList.remove("hidden");
  videoPlayer.loadSession(state.sessionId, [], state.preflight);
  videoPlayer.enterCalibrationMode();
}

async function handleIngestResponse(ingestPromise) {
  try {
    state.manualQuad = null;
    state.manualQuadTimeSec = 0;
    setProgress(true, "영상 수집 및 전처리 중...", 10);
    const resp = await ingestPromise;
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.detail || "영상 불러오기에 실패했습니다.");
    }
    const { session_id, meta } = await resp.json();
    state.sessionId = session_id;
    if (meta?.duration_sec) {
      tabViewer.setDuration?.(meta.duration_sec);
    }

    setProgress(true, "사전 가시성(지판·양손·음색) 스캔 중...", 25);
    const opts = settingsManager.getOptions();
    const pfResp = await fetch(`/api/preflight/${session_id}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ left_handed: opts.left_handed }),
    });
    if (!pfResp.ok) throw new Error("사전 진단 스캔 실패");
    state.preflight = await pfResp.json();

    if (state.preflight.backing_track_detected) {
      settingsManager.setBackingRecommended(true);
    }

    setProgress(false);

    if (state.preflight.has_warnings) {
      showDiagnosticModal(diagModalRoot, state.preflight, {
        onProceed: () => startTranscription(),
        onCalibrate: () => enterCalibrateWorkspace(),
        onCancel: () => setProgress(false),
      });
    } else {
      await startTranscription();
    }
  } catch (err) {
    setProgress(false);
    alert(err.message || String(err));
  }
}

async function startTranscription() {
  if (!state.sessionId) return;
  const opts = settingsManager.getOptions();
  const payload = {
    ...opts,
    manual_quad: state.manualQuad,
    manual_quad_time_sec: state.manualQuadTimeSec || 0,
  };

  setProgress(true, "분석 작업 대기 중...", 5);
  const startResp = await fetch(`/api/transcribe/${state.sessionId}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!startResp.ok) {
    setProgress(false);
    alert("분석 시작에 실패했습니다.");
    return;
  }

  while (true) {
    await new Promise((r) => setTimeout(r, 700));
    const jobResp = await fetch(`/api/jobs/${state.sessionId}`);
    if (!jobResp.ok) break;
    const job = await jobResp.json();
    setProgress(true, job.stage || "분석 중...", job.percent || 0);

    if (job.status === "completed" && job.result) {
      state.result = job.result;
      setProgress(false);
      welcomeCard.classList.add("hidden");
      workspace.classList.remove("hidden");

      const dev = job.result.device_used;
      document.getElementById("device-status-text").textContent =
        `${dev.active_backend.toUpperCase()} · ${dev.device_name}`;

      videoPlayer.loadSession(state.sessionId, job.result.vision_overlays, state.preflight);
      miniFretboard.setResult(job.result);
      await tabViewer.loadResult(state.sessionId, job.result, true);
      miniFretboard.resize();
      break;
    }

    if (job.status === "failed") {
      setProgress(false);
      alert(`분석 오류: ${job.error || "알 수 없는 오류"}`);
      break;
    }
  }
}

function triggerDemo(variant) {
  handleIngestResponse(
    fetch("/api/ingest/demo", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ variant }),
    })
  );
}

async function boot() {
  const modes = await refreshDevicePill("auto");
  settingsManager.setDeviceModes(modes);

  document.getElementById("btn-open-settings").addEventListener("click", () => {
    settingsManager.open(Boolean(state.sessionId));
  });

  document.getElementById("welcome-demo-full")?.addEventListener("click", () => triggerDemo("full"));
  document.getElementById("welcome-demo-partial")?.addEventListener("click", () => triggerDemo("partial_missing_rh"));

  renderSourceInput(document.getElementById("source-bar"), {
    onUpload(file) {
      const fd = new FormData();
      fd.append("file", file);
      handleIngestResponse(fetch("/api/ingest/upload", { method: "POST", body: fd }));
    },
    onYoutube(payload) {
      const body =
        typeof payload === "string"
          ? { url: payload, start_time: null, end_time: null }
          : payload;
      handleIngestResponse(
        fetch("/api/ingest/youtube", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        })
      );
    },
    onDemo: triggerDemo,
  });
}

boot();
