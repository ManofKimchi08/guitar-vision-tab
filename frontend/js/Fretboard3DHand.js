const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

export const FINGER_COLORS_HEX = {
  0: "#94a3b8",
  1: "#38bdf8",
  2: "#34d399",
  3: "#fbbf24",
  4: "#f472b6",
};

const FINGER_COLORS_RGB = {
  0: [0.58, 0.64, 0.72],
  1: [0.22, 0.74, 0.97],
  2: [0.20, 0.83, 0.60],
  3: [0.98, 0.75, 0.14],
  4: [0.96, 0.45, 0.71],
};

// High-to-low [1e..6E] fallback MIDI table matching backend TUNING_PRESETS
const TUNING_PRESETS_HIGH_TO_LOW = {
  standard: [64, 59, 55, 50, 45, 40],
  drop_d: [64, 59, 55, 50, 45, 38],
  half_step_down: [63, 58, 54, 49, 44, 39],
  full_step_down: [62, 57, 53, 48, 43, 38],
  drop_c: [62, 57, 53, 48, 43, 36],
  dadgad: [62, 57, 55, 50, 45, 38],
  open_d: [62, 57, 54, 50, 45, 38],
  open_g: [62, 59, 55, 50, 43, 38],
  facgce: [64, 60, 55, 48, 45, 41],
};

// 1:1 Luthier Blueprint Scale Constants (millimeters -> world units)
const MM = 1.45;
const SCALE_MM = 648.0; // Standard 25.5" scale length
const ORIGIN_MM = 310.0; // Centers full guitar (headstock tip -178 mm .. body butt +834 mm)
const NUT_HALF_MM = 21.5; // 43.0 mm nut width
const F22_HALF_MM = 28.4; // 56.8 mm width at 22nd fret
const NUT_STR_HALF_MM = 17.8; // 35.6 mm string spread at nut
const BRIDGE_STR_HALF_MM = 26.25; // 52.5 mm string spread at bridge saddles

/**
 * Convert backend TranscriptionResult tuning (6->1 low-to-high + capo)
 * into WebGL fretboard string order (1->6 high-to-low).
 */
export function resolveTuningHighToLow(result) {
  const capo = Number(result?.capo || 0);
  if (Array.isArray(result?.tuning_midi) && result.tuning_midi.length === 6) {
    return [...result.tuning_midi].reverse().map((m) => Number(m) + capo);
  }
  const base =
    TUNING_PRESETS_HIGH_TO_LOW[result?.tuning || "standard"] ||
    TUNING_PRESETS_HIGH_TO_LOW.standard;
  return base.map((m) => m + capo);
}

function _fretDistMm(f) {
  if (f <= 0) return 0;
  return SCALE_MM * (1.0 - Math.pow(2.0, -f / 12.0));
}

/**
 * Collect actively pressed notes (separating stale let-ring decay beyond 94 mm span),
 * opening preview fallback, guitar body model type, and nearest vision hints.
 */
export function resolveHandFrameData(result, currentTime, selectedNote = null, isPlaying = false) {
  const notes = result?.notes || [];
  const tSec = Number(currentTime || 0);

  const overlapping = notes.filter(
    (n) => tSec >= n.time_sec - 0.035 && tSec <= n.time_sec + Math.max(0.20, n.duration_sec)
  );

  let activeNotes = [];
  if (overlapping.length > 0) {
    // Separate current onset cluster from older let-ring sustain tails
    const latestOnset = Math.max(...overlapping.map((n) => n.time_sec));
    const currentCluster = overlapping.filter((n) => Math.abs(n.time_sec - latestOnset) <= 0.065);
    const usedStrings = new Set(currentCluster.map((n) => n.string));
    const frettedVals = currentCluster.filter((n) => (n.fret || 0) > 0).map((n) => n.fret);
    activeNotes = [...currentCluster];

    const older = overlapping
      .filter((n) => n.time_sec < latestOnset - 0.065)
      .sort((a, b) => b.time_sec - a.time_sec);
    for (const n of older) {
      if (usedStrings.has(n.string)) continue;
      if ((n.fret || 0) <= 0) {
        activeNotes.push(n);
        usedStrings.add(n.string);
        continue;
      }
      const candFrets = [...frettedVals, n.fret];
      const minF = Math.min(...candFrets);
      const maxF = Math.max(...candFrets);
      if (maxF - minF <= 4 && _fretDistMm(maxF) - _fretDistMm(minF) <= 94.0) {
        activeNotes.push(n);
        usedStrings.add(n.string);
        frettedVals.push(n.fret);
      }
    }
  }

  if (!isPlaying && !activeNotes.length && !selectedNote && notes.length && tSec <= notes[0].time_sec + 0.05) {
    const firstT = notes[0].time_sec;
    activeNotes = notes.filter((n) => n.time_sec <= firstT + 0.08);
  }

  if (!activeNotes.length && selectedNote) {
    activeNotes = [selectedNote];
  }

  let visionIsBarre = false;
  let visionFretWindow = null;
  let visionFingerCurls = null;
  const overlays = result?.vision_overlays || [];
  if (overlays.length) {
    let bestFrame = null;
    let bestDt = 0.251;
    for (const ov of overlays) {
      const dt = Math.abs((ov.time_sec || 0) - tSec);
      if (dt < bestDt) {
        bestDt = dt;
        bestFrame = ov;
      }
    }
    if (bestFrame) {
      visionIsBarre = Boolean(bestFrame.is_barre);
      if (Array.isArray(bestFrame.active_fret_window) && bestFrame.active_fret_window.length === 2) {
        visionFretWindow = bestFrame.active_fret_window;
      }
      if (Array.isArray(bestFrame.left_hand_finger_curls) && bestFrame.left_hand_finger_curls.length === 4) {
        visionFingerCurls = bestFrame.left_hand_finger_curls;
      }
    }
  }

  const guitarType = result?.guitar_type === "acoustic" ? "acoustic" : "electric";

  return {
    activeNotes,
    tuningMidi: resolveTuningHighToLow(result),
    guitarType,
    capoFret: Math.max(0, Math.min(12, Number(result?.capo || 0))),
    tSec,
    isPlaying: Boolean(isPlaying),
    visionIsBarre,
    visionFretWindow,
    visionFingerCurls,
  };
}

// ============================================================================
// Column-Major Mat4 & Vec3 Math Helpers
// ============================================================================
function v3Sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function v3Add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function v3Cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function v3Dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function v3Norm(a) {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
}
function m4Identity() {
  const m = new Float32Array(16);
  m[0] = 1; m[5] = 1; m[10] = 1; m[15] = 1;
  return m;
}
function m4Mul(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}
function m4Translate(x, y, z) {
  const m = m4Identity();
  m[12] = x; m[13] = y; m[14] = z;
  return m;
}
function m4RotX(rad) {
  const m = m4Identity();
  const c = Math.cos(rad), s = Math.sin(rad);
  m[5] = c; m[6] = s; m[9] = -s; m[10] = c;
  return m;
}
function m4RotZ(rad) {
  const m = m4Identity();
  const c = Math.cos(rad), s = Math.sin(rad);
  m[0] = c; m[1] = s; m[4] = -s; m[5] = c;
  return m;
}
function m4Perspective(fovYRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovYRad * 0.5);
  const nf = 1.0 / (near - far);
  const m = new Float32Array(16);
  m[0] = f / aspect;
  m[5] = f;
  m[10] = (far + near) * nf;
  m[11] = -1;
  m[14] = 2 * far * near * nf;
  return m;
}
function m4Ortho(left, right, bottom, top, near, far) {
  const lr = 1 / (left - right);
  const bt = 1 / (bottom - top);
  const nf = 1 / (near - far);
  const m = new Float32Array(16);
  m[0] = -2 * lr;
  m[5] = -2 * bt;
  m[10] = 2 * nf;
  m[12] = (left + right) * lr;
  m[13] = (top + bottom) * bt;
  m[14] = (far + near) * nf;
  m[15] = 1;
  return m;
}
function m4LookAt(eye, target, up) {
  const z = v3Norm(v3Sub(eye, target));
  const x = v3Norm(v3Cross(up, z));
  const y = v3Cross(z, x);
  const m = m4Identity();
  m[0] = x[0]; m[4] = x[1]; m[8] = x[2];  m[12] = -v3Dot(x, eye);
  m[1] = y[0]; m[5] = y[1]; m[9] = y[2];  m[13] = -v3Dot(y, eye);
  m[2] = z[0]; m[6] = z[1]; m[10] = z[2]; m[14] = -v3Dot(z, eye);
  return m;
}
function m4Project(m, p, w, h) {
  const x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12];
  const y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
  const z = m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14];
  const ww = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
  if (Math.abs(ww) < 1e-5) return { x: -999, y: -999, z: 1, visible: false };
  const nx = x / ww, ny = y / ww, nz = z / ww;
  return {
    x: (nx * 0.5 + 0.5) * w,
    y: (1.0 - (ny * 0.5 + 0.5)) * h,
    z: nz,
    visible: ww > 0,
  };
}

// ============================================================================
// 2D Closed Catmull-Rom Spline & Ear-Clipping Triangulator for True Silhouettes
// ============================================================================
function signedArea2D(pts) {
  let a = 0;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    const q = pts[(i + 1) % pts.length];
    a += p[0] * q[1] - q[0] * p[1];
  }
  return a * 0.5;
}

function flipYContour(pts) {
  return pts.map(([x, y]) => [x, -y]).reverse();
}

function resampleClosedCatmull2D(ctrlPts, subdiv = 5) {
  const n = ctrlPts.length;
  const out = [];
  for (let i = 0; i < n; i++) {
    const p0 = ctrlPts[(i - 1 + n) % n];
    const p1 = ctrlPts[i];
    const p2 = ctrlPts[(i + 1) % n];
    const p3 = ctrlPts[(i + 2) % n];
    for (let k = 0; k < subdiv; k++) {
      const t = k / subdiv;
      const t2 = t * t;
      const t3 = t2 * t;
      const x = 0.5 * (
        2 * p1[0] +
        (-p0[0] + p2[0]) * t +
        (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
        (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
      );
      const y = 0.5 * (
        2 * p1[1] +
        (-p0[1] + p2[1]) * t +
        (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
        (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
      );
      out.push([x, y]);
    }
  }
  if (signedArea2D(out) < 0) out.reverse();
  return out;
}

function cross2D(a, b, c) {
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

function insetContour2D(ptsMmRaw, insetMm) {
  const pts = signedArea2D(ptsMmRaw) < 0 ? ptsMmRaw.slice().reverse() : ptsMmRaw;
  const n = pts.length;
  const out = [];
  for (let i = 0; i < n; i++) {
    const pPrev = pts[(i - 1 + n) % n];
    const pNext = pts[(i + 1) % n];
    const tx = pNext[0] - pPrev[0];
    const ty = pNext[1] - pPrev[1];
    const len = Math.hypot(tx, ty) || 1;
    const nx = ty / len;
    const ny = -tx / len;
    out.push([pts[i][0] - nx * insetMm, pts[i][1] - ny * insetMm]);
  }
  return out;
}

function pointInTri2D(p, a, b, c) {
  const d1 = cross2D(p, a, b);
  const d2 = cross2D(p, b, c);
  const d3 = cross2D(p, c, a);
  const hasNeg = d1 < 0 || d2 < 0 || d3 < 0;
  const hasPos = d1 > 0 || d2 > 0 || d3 > 0;
  return !(hasNeg && hasPos);
}

function earClipTriangulate2D(ptsInput) {
  const pts = signedArea2D(ptsInput) < 0 ? ptsInput.slice().reverse() : ptsInput;
  const idx = pts.map((_, i) => i);
  const tris = [];
  let guard = pts.length * pts.length + 32;

  while (idx.length > 3 && guard-- > 0) {
    let clipped = false;
    const len = idx.length;
    for (let i = 0; i < len; i++) {
      const i0 = idx[(i - 1 + len) % len];
      const i1 = idx[i];
      const i2 = idx[(i + 1) % len];
      const a = pts[i0], b = pts[i1], c = pts[i2];
      if (cross2D(a, b, c) <= 1e-5) continue;

      let contains = false;
      for (let j = 0; j < len; j++) {
        const ij = idx[j];
        if (ij === i0 || ij === i1 || ij === i2) continue;
        if (pointInTri2D(pts[ij], a, b, c)) {
          contains = true;
          break;
        }
      }
      if (!contains) {
        tris.push([i0, i1, i2]);
        idx.splice(i, 1);
        clipped = true;
        break;
      }
    }
    if (!clipped) break;
  }
  if (idx.length === 3) {
    tris.push([idx[0], idx[1], idx[2]]);
  }
  return tris;
}

// ============================================================================
// Interleaved Geometry Builder (11 floats per vertex)
// [px, py, pz, nx, ny, nz, r, g, b, matId, matParam]
// ============================================================================
class MeshBuilder {
  constructor() {
    this.data = [];
  }
  reset() {
    this.data.length = 0;
  }
  v(p, n, col, matId, matParam = 0) {
    this.data.push(
      p[0], p[1], p[2],
      n[0], n[1], n[2],
      col[0], col[1], col[2],
      matId, matParam
    );
  }
  tri(p1, n1, p2, n2, p3, n3, col, matId, matParam = 0) {
    this.v(p1, n1, col, matId, matParam);
    this.v(p2, n2, col, matId, matParam);
    this.v(p3, n3, col, matId, matParam);
  }
  quad(p1, p2, p3, p4, col, matId, matParam = 0) {
    const n = v3Norm(v3Cross(v3Sub(p2, p1), v3Sub(p3, p1)));
    this.tri(p1, n, p2, n, p3, n, col, matId, matParam);
    this.tri(p1, n, p3, n, p4, n, col, matId, matParam);
  }
  box(x0, x1, y0, y1, z0, z1, col, matId, matParam = 0) {
    this.quad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], col, matId, matParam);
    this.quad([x0, y1, z0], [x1, y1, z0], [x1, y0, z0], [x0, y0, z0], col, matId, matParam);
    this.quad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], col, matId, matParam);
    this.quad([x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1], col, matId, matParam);
    this.quad([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1], col, matId, matParam);
    this.quad([x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], col, matId, matParam);
  }
  cylinderZ(center, rBot, rTop, z0, z1, segs, col, matId, matParam = 0) {
    for (let i = 0; i < segs; i++) {
      const a0 = (i / segs) * Math.PI * 2;
      const a1 = ((i + 1) / segs) * Math.PI * 2;
      const c0 = Math.cos(a0), s0 = Math.sin(a0);
      const c1 = Math.cos(a1), s1 = Math.sin(a1);
      const b0 = [center[0] + rBot * c0, center[1] + rBot * s0, z0];
      const b1 = [center[0] + rBot * c1, center[1] + rBot * s1, z0];
      const t0 = [center[0] + rTop * c0, center[1] + rTop * s0, z1];
      const t1 = [center[0] + rTop * c1, center[1] + rTop * s1, z1];
      const n0 = v3Norm([c0, s0, (rBot - rTop) / Math.max(0.1, z1 - z0)]);
      const n1 = v3Norm([c1, s1, (rBot - rTop) / Math.max(0.1, z1 - z0)]);
      this.tri(b0, n0, b1, n1, t1, n1, col, matId, matParam);
      this.tri(b0, n0, t1, n1, t0, n0, col, matId, matParam);
      this.tri([center[0], center[1], z1], [0, 0, 1], t0, [0, 0, 1], t1, [0, 0, 1], col, matId, matParam);
      this.tri([center[0], center[1], z0], [0, 0, -1], b1, [0, 0, -1], b0, [0, 0, -1], col, matId, matParam);
    }
  }
  diskZ(cx, cy, z, radius, segs, col, matId, matParam = 0) {
    for (let i = 0; i < segs; i++) {
      const a0 = (i / segs) * Math.PI * 2;
      const a1 = ((i + 1) / segs) * Math.PI * 2;
      this.tri(
        [cx, cy, z], [0, 0, 1],
        [cx + Math.cos(a0) * radius, cy + Math.sin(a0) * radius, z], [0, 0, 1],
        [cx + Math.cos(a1) * radius, cy + Math.sin(a1) * radius, z], [0, 0, 1],
        col, matId, matParam
      );
    }
  }
  ellipsoid(center, rx, ry, rz, latSegs, lonSegs, col, matId, matParam = 0) {
    for (let i = 0; i < latSegs; i++) {
      const t0 = -Math.PI * 0.5 + (i / latSegs) * Math.PI;
      const t1 = -Math.PI * 0.5 + ((i + 1) / latSegs) * Math.PI;
      const ct0 = Math.cos(t0), st0 = Math.sin(t0);
      const ct1 = Math.cos(t1), st1 = Math.sin(t1);
      for (let j = 0; j < lonSegs; j++) {
        const p0 = (j / lonSegs) * Math.PI * 2;
        const p1 = ((j + 1) / lonSegs) * Math.PI * 2;
        const cp0 = Math.cos(p0), sp0 = Math.sin(p0);
        const cp1 = Math.cos(p1), sp1 = Math.sin(p1);
        const mk = (ct, st, cp, sp) => {
          const pos = [center[0] + rx * ct * cp, center[1] + ry * ct * sp, center[2] + rz * st];
          const nrm = v3Norm([ct * cp / (rx || 1), ct * sp / (ry || 1), st / (rz || 1)]);
          return { pos, nrm };
        };
        const a = mk(ct0, st0, cp0, sp0);
        const b = mk(ct0, st0, cp1, sp1);
        const c = mk(ct1, st1, cp1, sp1);
        const d = mk(ct1, st1, cp0, sp0);
        this.tri(a.pos, a.nrm, b.pos, b.nrm, c.pos, c.nrm, col, matId, matParam);
        this.tri(a.pos, a.nrm, c.pos, c.nrm, d.pos, d.nrm, col, matId, matParam);
      }
    }
  }
  ringOnPlane(center, rInner, rOuter, zH, segs, col, matId, matParam = 0) {
    for (let j = 0; j < segs; j++) {
      const a0 = (j / segs) * Math.PI * 2;
      const a1 = ((j + 1) / segs) * Math.PI * 2;
      const c0 = Math.cos(a0), s0 = Math.sin(a0);
      const c1 = Math.cos(a1), s1 = Math.sin(a1);
      const i0 = [center[0] + rInner * c0, center[1] + rInner * s0, center[2]];
      const i1 = [center[0] + rInner * c1, center[1] + rInner * s1, center[2]];
      const o0 = [center[0] + rOuter * c0, center[1] + rOuter * s0, center[2]];
      const o1 = [center[0] + rOuter * c1, center[1] + rOuter * s1, center[2]];
      const i0T = [i0[0], i0[1], i0[2] + zH];
      const i1T = [i1[0], i1[1], i1[2] + zH];
      const o0T = [o0[0], o0[1], o0[2] + zH];
      const o1T = [o1[0], o1[1], o1[2] + zH];
      this.tri(i0T, [0, 0, 1], o0T, [0, 0, 1], o1T, [0, 0, 1], col, matId, matParam);
      this.tri(i0T, [0, 0, 1], o1T, [0, 0, 1], i1T, [0, 0, 1], col, matId, matParam);
      const nOut = [c0, s0, 0];
      this.tri(o0, nOut, o1, [c1, s1, 0], o1T, [c1, s1, 0], col, matId, matParam);
      this.tri(o0, nOut, o1T, [c1, s1, 0], o0T, nOut, col, matId, matParam);
    }
  }
  /**
   * Extrude a closed 2D millimeter contour into a solid 3D guitar body/headstock/pickguard
   * with smooth rounded edge bevels and analytical outward normals.
   */
  extrudeContourBeveled(
    ptsMmRaw,
    ptToWorld,
    dirSign,
    zTopMmFn,
    zBotMmFn,
    bevelMm,
    topCol,
    sideCol,
    matTop = 2.0,
    matSide = 2.0,
    matTopParam = 0.0,
    matSideParam = 0.0
  ) {
    const ptsMm = signedArea2D(ptsMmRaw) < 0 ? ptsMmRaw.slice().reverse() : ptsMmRaw;
    const n = ptsMm.length;
    if (n < 3) return;

    // Outward 2D unit normals along CCW contour
    const normals2D = [];
    for (let i = 0; i < n; i++) {
      const pPrev = ptsMm[(i - 1 + n) % n];
      const pNext = ptsMm[(i + 1) % n];
      const tx = pNext[0] - pPrev[0];
      const ty = pNext[1] - pPrev[1];
      const len = Math.hypot(tx, ty) || 1;
      normals2D.push([ty / len, -tx / len]);
    }

    // Build inset ring slightly inside contour for smooth top/bottom bevel shoulders
    const insetPts = [];
    const ringCount = bevelMm > 0.01 ? 5 : 2;
    const rings = [];

    for (let r = 0; r < ringCount; r++) {
      const ring = [];
      let insetFrac = 0;
      let zDrop = 0;
      let nz = 0;
      let nOutScale = 1;
      if (ringCount === 5) {
        if (r === 0) { insetFrac = 1.0; zDrop = 0.0; nOutScale = 0.25; nz = 0.97; }
        else if (r === 1) { insetFrac = 0.35; zDrop = bevelMm * 0.32; nOutScale = 0.72; nz = 0.69; }
        else if (r === 2) { insetFrac = 0.0; zDrop = bevelMm; nOutScale = 1.0; nz = 0.0; }
        else if (r === 3) { insetFrac = 0.0; zDrop = -1.0; nOutScale = 1.0; nz = 0.0; } // bottom shoulder
        else { insetFrac = 0.85; zDrop = -2.0; nOutScale = 0.35; nz = -0.94; }
      } else {
        insetFrac = 0;
        zDrop = r === 0 ? 0 : -1.0;
        nOutScale = 1.0;
        nz = 0.0;
      }

      for (let i = 0; i < n; i++) {
        const p = ptsMm[i];
        const nm = normals2D[i];
        const xMm = p[0] - nm[0] * bevelMm * insetFrac;
        const yMm = p[1] - nm[1] * bevelMm * insetFrac;
        const zTop = zTopMmFn(xMm, yMm);
        const zBot = zBotMmFn(xMm, yMm);
        let zMm = zTop;
        if (ringCount === 5) {
          if (r === 0) zMm = zTop;
          else if (r === 1) zMm = zTop - zDrop;
          else if (r === 2) zMm = zTop - bevelMm;
          else if (r === 3) zMm = Math.min(zTop - bevelMm, zBot + bevelMm);
          else zMm = zBot;
        } else {
          zMm = r === 0 ? zTop : zBot;
        }
        const wp = ptToWorld(xMm, yMm, zMm);
        const wn = v3Norm([nm[0] * nOutScale * dirSign, nm[1] * nOutScale, nz]);
        ring.push({ p: wp, n: wn });
        if (r === 0) insetPts.push([xMm, yMm]);
      }
      rings.push(ring);
    }

    // Side & bevel quads between adjacent rings
    for (let r = 0; r < ringCount - 1; r++) {
      const rA = rings[r];
      const rB = rings[r + 1];
      const isTopBevel = r === 0 && ringCount === 5;
      const col = isTopBevel ? topCol : sideCol;
      const mat = isTopBevel ? matTop : matSide;
      const mp = isTopBevel ? matTopParam : matSideParam;
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n;
        this.tri(rA[i].p, rA[i].n, rB[i].p, rB[i].n, rB[j].p, rB[j].n, col, mat, mp);
        this.tri(rA[i].p, rA[i].n, rB[j].p, rB[j].n, rA[j].p, rA[j].n, col, mat, mp);
      }
    }

    // Triangulate top & bottom caps from clean inset/outer contour
    const tris = earClipTriangulate2D(insetPts);
    const topUp = v3Norm([0, 0, 1]);
    const botDn = v3Norm([0, 0, -1]);
    const topRing = rings[0];
    const botRing = rings[ringCount - 1];
    for (const [i0, i1, i2] of tris) {
      this.tri(topRing[i0].p, topUp, topRing[i1].p, topUp, topRing[i2].p, topUp, topCol, matTop, matTopParam);
      this.tri(botRing[i0].p, botDn, botRing[i2].p, botDn, botRing[i1].p, botDn, sideCol, matSide, matSideParam);
    }
  }
  splineTube(rings, sides, colFn, matId, matParam = 0, flatX = 1.0, flatZ = 1.0, capEnds = true) {
    if (rings.length < 2) return;
    const frames = [];
    let prevU = null;
    for (let i = 0; i < rings.length; i++) {
      const pPrev = rings[Math.max(0, i - 1)].p;
      const pNext = rings[Math.min(rings.length - 1, i + 1)].p;
      const T = v3Norm(v3Sub(pNext, pPrev));
      let ref = prevU ? prevU : (Math.abs(T[2]) < 0.88 ? [0, 0, 1] : [0, 1, 0]);
      const dotTR = v3Dot(T, ref);
      let U = [ref[0] - dotTR * T[0], ref[1] - dotTR * T[1], ref[2] - dotTR * T[2]];
      if (Math.hypot(U[0], U[1], U[2]) < 1e-4) {
        ref = Math.abs(T[0]) < 0.85 ? [1, 0, 0] : [0, 1, 0];
        const d2 = v3Dot(T, ref);
        U = [ref[0] - d2 * T[0], ref[1] - d2 * T[1], ref[2] - d2 * T[2]];
      }
      U = v3Norm(U);
      const V = v3Norm(v3Cross(T, U));
      prevU = U;
      frames.push({
        p: rings[i].p,
        r: rings[i].r,
        rxScale: rings[i].rxScale || flatX,
        rzScale: rings[i].rzScale || flatZ,
        T,
        U,
        V,
        u: i / (rings.length - 1),
        tint: rings[i].tint || 1.0,
      });
    }

    for (let i = 0; i < frames.length - 1; i++) {
      const f0 = frames[i], f1 = frames[i + 1];
      const c0 = colFn(f0.u, f0.tint), c1 = colFn(f1.u, f1.tint);
      for (let j = 0; j < sides; j++) {
        const a0 = (j / sides) * Math.PI * 2;
        const a1 = ((j + 1) / sides) * Math.PI * 2;
        const mk = (f, a) => {
          const ca = Math.cos(a), sa = Math.sin(a);
          const ox = f.V[0] * ca * f.rxScale + f.U[0] * sa * f.rzScale;
          const oy = f.V[1] * ca * f.rxScale + f.U[1] * sa * f.rzScale;
          const oz = f.V[2] * ca * f.rxScale + f.U[2] * sa * f.rzScale;
          return {
            pos: [f.p[0] + f.r * ox, f.p[1] + f.r * oy, f.p[2] + f.r * oz],
            nrm: v3Norm([
              ox / (f.rxScale * f.rxScale || 1),
              oy / (f.rxScale * f.rxScale || 1),
              oz / (f.rzScale * f.rzScale || 1),
            ]),
          };
        };
        const p00 = mk(f0, a0), p01 = mk(f0, a1);
        const p10 = mk(f1, a0), p11 = mk(f1, a1);
        this.v(p00.pos, p00.nrm, c0, matId, matParam);
        this.v(p01.pos, p01.nrm, c0, matId, matParam);
        this.v(p11.pos, p11.nrm, c1, matId, matParam);
        this.v(p00.pos, p00.nrm, c0, matId, matParam);
        this.v(p11.pos, p11.nrm, c1, matId, matParam);
        this.v(p10.pos, p10.nrm, c1, matId, matParam);
      }
    }

    if (capEnds) {
      const cap = (f, dir) => {
        const col = colFn(f.u, f.tint);
        const r = f.r;
        const layers = 4;
        for (let l = 0; l < layers; l++) {
          const ph0 = (l / layers) * (Math.PI * 0.5);
          const ph1 = ((l + 1) / layers) * (Math.PI * 0.5);
          const cr0 = Math.cos(ph0), sr0 = Math.sin(ph0);
          const cr1 = Math.cos(ph1), sr1 = Math.sin(ph1);
          for (let j = 0; j < sides; j++) {
            const a0 = (j / sides) * Math.PI * 2;
            const a1 = ((j + 1) / sides) * Math.PI * 2;
            const mk = (cr, sr, a) => {
              const ca = Math.cos(a), sa = Math.sin(a);
              const ox = (f.V[0] * ca * f.rxScale + f.U[0] * sa * f.rzScale) * cr + f.T[0] * dir * sr * 0.92;
              const oy = (f.V[1] * ca * f.rxScale + f.U[1] * sa * f.rzScale) * cr + f.T[1] * dir * sr * 0.92;
              const oz = (f.V[2] * ca * f.rxScale + f.U[2] * sa * f.rzScale) * cr + f.T[2] * dir * sr * 0.92;
              return { pos: [f.p[0] + r * ox, f.p[1] + r * oy, f.p[2] + r * oz], nrm: v3Norm([ox, oy, oz]) };
            };
            const q00 = mk(cr0, sr0, a0), q01 = mk(cr0, sr0, a1);
            const q10 = mk(cr1, sr1, a0), q11 = mk(cr1, sr1, a1);
            this.tri(q00.pos, q00.nrm, q01.pos, q01.nrm, q11.pos, q11.nrm, col, matId, matParam);
            this.tri(q00.pos, q00.nrm, q11.pos, q11.nrm, q10.pos, q10.nrm, col, matId, matParam);
          }
        }
      };
      cap(frames[0], -1);
      cap(frames[frames.length - 1], 1);
    }
  }
  toFloat32() {
    return new Float32Array(this.data);
  }
}

// ============================================================================
// GLSL ES 3.00 Shaders (Shadow Map Pass + Main 3-Point Opaque Studio Pass)
// ============================================================================
const SHADOW_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
uniform mat4 uLightVP;
void main() {
  gl_Position = uLightVP * vec4(aPos, 1.0);
}`;

const SHADOW_FS = `#version 300 es
precision highp float;
void main() {}`;

const MAIN_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
layout(location = 3) in vec2 aMat;

uniform mat4 uVP;
uniform mat4 uLightVP;

out vec3 vPos;
out vec3 vNormal;
out vec3 vColor;
out vec2 vMat;
out vec4 vLightSpace;

void main() {
  vPos = aPos;
  vNormal = normalize(aNormal);
  vColor = aColor;
  vMat = aMat;
  vLightSpace = uLightVP * vec4(aPos, 1.0);
  gl_Position = uVP * vec4(aPos, 1.0);
}`;

const MAIN_FS = `#version 300 es
precision highp float;

in vec3 vPos;
in vec3 vNormal;
in vec3 vColor;
in vec2 vMat;
in vec4 vLightSpace;

uniform sampler2D uShadowMap;
uniform vec3 uCamPos;
uniform vec3 uKeyDir;
uniform float uWoodMode;
uniform int uMaxFrets;
uniform vec4 uContacts[6];
uniform float uFretWx[26];
uniform float uActiveFretMask[26];
uniform float uPassAlpha;

out vec4 fragColor;

float sampleShadowPCF(vec4 lsPos, vec3 N, vec3 L) {
  vec3 proj = lsPos.xyz / max(lsPos.w, 1e-5);
  proj = proj * 0.5 + 0.5;
  if (proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0 || proj.z > 1.0) {
    return 1.0;
  }
  float bias = max(0.0020, 0.0068 * (1.0 - max(dot(N, L), 0.0)));
  float texel = 1.0 / 2048.0;
  float shadow = 0.0;
  for (int x = -1; x <= 1; x++) {
    for (int y = -1; y <= 1; y++) {
      float pcfDepth = texture(uShadowMap, proj.xy + vec2(float(x), float(y)) * texel * 1.35).r;
      shadow += (proj.z - bias > pcfDepth) ? 0.0 : 1.0;
    }
  }
  return shadow / 9.0;
}

float computeContactAO(vec3 pos, vec3 N) {
  float ao = 1.0;
  for (int i = 0; i < 6; i++) {
    if (uContacts[i].w > 0.5) {
      float d = length(pos - uContacts[i].xyz);
      float local = mix(0.24, 1.0, smoothstep(2.0, 14.5, d));
      ao = min(ao, local);
    }
  }
  return mix(1.0, ao, smoothstep(0.2, 0.9, max(N.z, 0.0)));
}

void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPos - vPos);
  vec3 L = normalize(uKeyDir);
  vec3 Lfill = normalize(vec3(-L.x * 0.9, 0.58, 0.52));
  vec3 H = normalize(L + V);

  float matId = vMat.x;
  float param = vMat.y;
  float shadow = sampleShadowPCF(vLightSpace, N, L);
  vec3 baseCol = vColor;

  float ndl = max(dot(N, L), 0.0);
  float ndf = max(dot(N, Lfill), 0.0);
  float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.5);

  vec3 color = vec3(0.0);

  if (matId < 0.5) {
    // 0: Fretboard wood (Ebony / Maple) + longitudinal grain + pressed fret spotlight + contact AO
    float grain = sin(vPos.y * 0.85 + sin(vPos.x * 0.025) * 2.0) * 0.5 + 0.5;
    float grainFine = sin(vPos.y * 2.6 + vPos.x * 0.015) * 0.5 + 0.5;
    baseCol *= mix(0.90, 1.10, grain * 0.7 + grainFine * 0.3);

    float fretGlow = 0.0;
    for (int i = 1; i <= 24; i++) {
      if (i > uMaxFrets) break;
      if (uActiveFretMask[i] > 0.5) {
        float lo = min(uFretWx[i - 1], uFretWx[i]);
        float hi = max(uFretWx[i - 1], uFretWx[i]);
        if (vPos.x >= lo + 1.0 && vPos.x <= hi - 1.0 && abs(vPos.y) < 46.0) {
          fretGlow = 1.0;
        }
      }
    }

    float ao = computeContactAO(vPos, N);
    float spec = pow(max(dot(N, H), 0.0), uWoodMode > 1.5 ? 28.0 : 42.0) * (uWoodMode > 1.5 ? 0.14 : 0.22);
    float shMix = mix(0.18, 1.0, shadow);

    color = baseCol * (0.30 * ao + ndl * 0.95 * shMix * ao + ndf * 0.28 * vec3(0.76, 0.88, 1.0) * ao);
    color += vec3(1.0, 0.97, 0.91) * spec * shMix * ao;
    if (uWoodMode > 1.5) {
      color = mix(color, color * vec3(0.58, 0.74, 1.08) + vec3(0.0, 0.06, 0.24), fretGlow * 0.55);
    } else {
      color += mix(vec3(0.0), vec3(0.14, 0.25, 0.38) * mix(0.55, 1.0, shadow), fretGlow);
    }
  } else if (matId < 1.5) {
    // 1: Chrome / nickel fretwire, tuners, pickup poles, bridge saddles, capo bar, strings
    bool isChromeHw = (param > 0.52 && param < 0.72);
    bool isWound = (param > 0.2 && param < 0.45) || (param > 1.15);
    bool isActiveStr = (param > 0.85);
    if (isWound) {
      float coil = sin(vPos.x * 3.45) * 0.5 + 0.5;
      baseCol *= mix(0.84, 1.08, coil);
    }
    float shMix = mix(0.32, 1.0, shadow);
    float ao = computeContactAO(vPos, N);
    if (isChromeHw) {
      vec3 R = reflect(-V, N);
      float skyBand = smoothstep(-0.15, 0.78, R.z);
      float sideStudio = smoothstep(-0.55, 0.45, R.y * 0.75 + R.x * 0.35);
      float horizonDip = smoothstep(0.0, 0.32, abs(R.z - 0.08));
      vec3 envCol = mix(vec3(0.16, 0.19, 0.24), vec3(0.86, 0.89, 0.94), skyBand * 0.72 + sideStudio * 0.28);
      envCol = mix(vec3(0.11, 0.13, 0.17), envCol, horizonDip * 0.78 + 0.22);
      float specKey = pow(max(dot(N, H), 0.0), 115.0) * 1.10;
      vec3 Hfill = normalize(Lfill + V);
      float specFill = pow(max(dot(N, Hfill), 0.0), 42.0) * 0.34;
      color = baseCol * (0.16 * ao + ndl * 0.28 * shMix * ao) + envCol * (0.76 * mix(0.55, 1.0, shadow));
      color += vec3(1.0, 0.99, 0.97) * (specKey * shMix + specFill);
      color += vec3(0.78, 0.85, 0.95) * fresnel * 0.22;
    } else {
      float spec = pow(max(dot(N, H), 0.0), isWound ? 46.0 : 82.0) * (isWound ? 0.62 : 0.92);
      color = baseCol * (0.34 * ao + ndl * 0.92 * shMix * ao + ndf * 0.40 * vec3(0.80, 0.90, 1.0));
      color += vec3(1.0, 0.98, 0.95) * spec * shMix;
      color += baseCol * fresnel * 0.28;
      if (isActiveStr) {
        if (uWoodMode > 1.5) {
          vec3 mapleCore = mix(baseCol, vec3(0.06, 0.44, 1.00), 0.45);
          vec3 mapleRim = vec3(0.01, 0.09, 0.44);
          color = mix(mapleCore, mapleRim, clamp(fresnel * 1.18, 0.0, 0.82));
          color += vec3(0.22, 0.60, 1.00) * pow(max(dot(N, H), 0.0), 34.0) * 0.58;
        } else {
          color += baseCol * 0.48 + vec3(0.20, 0.26, 0.34);
        }
      }
    }
  } else if (matId < 2.5) {
    // 2: Lacquered guitar body, spruce top, pickguard, headstock, bone nut, binding
    float grainBody = param > 0.5 ? (sin(vPos.y * 0.55 + sin(vPos.x * 0.012) * 1.4) * 0.05 + 1.0) : 1.0;
    baseCol *= grainBody;
    float shMix = mix(0.28, 1.0, shadow);
    float gloss = param > 0.2 ? 52.0 : 36.0;
    float specAmt = param > 0.2 ? 0.34 : 0.22;
    float spec = pow(max(dot(N, H), 0.0), gloss) * specAmt;
    color = baseCol * (0.30 + ndl * 0.88 * shMix + ndf * 0.30 * vec3(0.80, 0.89, 1.0));
    color += vec3(1.0, 0.98, 0.95) * spec * shMix;
    color += vec3(0.75, 0.86, 1.0) * fresnel * 0.16;
  } else if (matId < 3.5) {
    // 3: Fixed 100% Opaque Realistic Warm Human Skin with Subsurface Wrap Diffuse
    float wrap = clamp((dot(N, L) + 0.42) / 1.42, 0.0, 1.0);
    float shMix = mix(0.34, 1.0, shadow);
    float sss = smoothstep(0.0, 0.55, wrap) * (1.0 - smoothstep(0.45, 1.0, wrap)) * 0.24;
    float spec = pow(max(dot(N, H), 0.0), 24.0) * 0.26 * shMix;
    vec3 fillCol = vec3(0.72, 0.86, 1.0);

    color = baseCol * (0.28 + wrap * 0.82 * shMix + ndf * 0.34 * fillCol);
    color += vec3(1.0, 0.68, 0.54) * sss * shMix;
    color += vec3(1.0, 0.96, 0.90) * spec;
    color += vec3(0.68, 0.84, 1.0) * fresnel * 0.32;
  } else if (matId < 4.5) {
    // 4: 100% Opaque glossy fingernail
    float shMix = mix(0.38, 1.0, shadow);
    float spec = pow(max(dot(N, H), 0.0), 84.0) * 0.68 * shMix;
    color = baseCol * (0.34 + ndl * 0.78 * shMix + ndf * 0.28);
    color += vec3(1.0) * spec;
  } else if (matId < 5.5) {
    // 5: 100% Opaque contact halo ring & finger ID band
    color = baseCol * (0.68 + ndl * 0.38) + baseCol * fresnel * 0.28;
  } else if (matId < 6.5) {
    // 6: Deep matte unlit acoustic soundhole cavity & output jack bore
    color = vec3(0.015, 0.012, 0.014);
  } else {
    // 7: Pure emissive active string outer glow sheath (non-premultiplied alpha)
    fragColor = vec4(clamp(baseCol, 0.0, 1.0), uPassAlpha);
    return;
  }

  color = color / (vec3(1.0) + max(color - vec3(0.85), vec3(0.0)) * 0.42);
  fragColor = vec4(clamp(color, 0.0, 1.0), 1.0);
}`;

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    console.error("Shader compile error:", gl.getShaderInfoLog(sh));
    return null;
  }
  return sh;
}

function createProgram(gl, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  if (!vs || !fs) return null;
  const p = gl.createProgram();
  gl.attachShader(p, vs);
  gl.attachShader(p, fs);
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    console.error("Program link error:", gl.getProgramInfoLog(p));
    return null;
  }
  return p;
}

/**
 * Self-contained WebGL2 Opaque 3D Guitar & Articulated Realistic-Skin Hand.
 * Built on exact 1:1 millimeter luthier blueprints (648.0 mm scale):
 *  - Electric: Fender Stratocaster (6-in-line scoop headstock, asymmetric double cutaway, 3 pickups, tremolo bridge)
 *  - Acoustic: OM Venetian-Cutaway (angled 3+3 headstock, rosette/soundhole, tortoiseshell guard, belly bridge)
 */
export class Fretboard3DHandGL {
  constructor(glCanvas, hudCanvas, opts = {}) {
    this.glCanvas = glCanvas;
    this.hudCanvas = hudCanvas;
    this.hudCtx = hudCanvas.getContext("2d");

    this.frets = 24;
    this.guitarType = opts.guitarType === "acoustic" ? "acoustic" : "electric";
    this.leftHand = Boolean(opts.leftHand);
    this.tiltDeg = opts.tiltDeg !== undefined ? opts.tiltDeg : 38;
    this.yawDeg = opts.yawDeg !== undefined ? opts.yawDeg : (this.leftHand ? 10 : -10);
    this.zoom = opts.zoom !== undefined ? opts.zoom : 1.02;
    this.panX = 0;
    this.panY = 0;
    this.compact = Boolean(opts.compact);
    this.wood = opts.wood === "maple" ? "maple" : "ebony";
    this.capoFret = Math.max(0, Math.min(12, Number(opts.capoFret) || 0));
    this.hudMode = opts.hudMode || (this.compact ? "compact" : "detailed");
    this.onCameraChange = opts.onCameraChange || null;

    this.handAnchorFretSmoothed = null;
    this.lastData = null;
    this._staticKey = "";
    this._staticVertCount = 0;
    this._dynVertCount = 0;
    this._auraVertCount = 0;
    this._drag = null;
    this.tunerPostsMm = [];

    this._recomputeFretPositions();

    this.gl = glCanvas.getContext("webgl2", {
      antialias: true,
      alpha: true,
      premultipliedAlpha: false,
    });
    this.ready = Boolean(this.gl);
    if (this.ready) {
      this._initGL();
    }
    this._bindGestures();
  }

  _recomputeFretPositions() {
    this.fretMmList = [];
    for (let f = 0; f <= this.frets; f++) {
      this.fretMmList.push(this.fretMm(f));
    }
  }

  setMaxFrets(_maxF) {
    // Full-body Custom 24 & OM Venetian-Cutaway silhouettes are built to exact 24F pocket geometry (491.5 mm)
    if (this.frets === 24) return;
    this.frets = 24;
    this._recomputeFretPositions();
    this._staticKey = "";
  }

  // Exact 12-TET distance from front face of bone nut (0 mm) toward bridge (648 mm)
  fretMm(f) {
    if (f <= 0) return 0;
    return SCALE_MM * (1.0 - Math.pow(2.0, -f / 12.0));
  }

  pressMm(f) {
    if (f <= 0) return 0;
    const x0 = this.fretMm(f - 1);
    const x1 = this.fretMm(f);
    return x0 + (x1 - x0) * 0.65;
  }

  halfNeckMm(xMm) {
    const t = Math.max(0, Math.min(1.15, xMm / 466.0));
    return NUT_HALF_MM + (F22_HALF_MM - NUT_HALF_MM) * t;
  }

  // True upright right-handed string order: +Y (top) = 6E bass, -Y (bottom) = 1e treble
  strYMm(sIdx, xMm) {
    const t = Math.max(0, Math.min(1.0, xMm / SCALE_MM));
    const hs = NUT_STR_HALF_MM + (BRIDGE_STR_HALF_MM - NUT_STR_HALF_MM) * t;
    return -hs + sIdx * ((hs * 2) / 5);
  }

  archZMm(yMm) {
    const ny = Math.max(-1, Math.min(1, yMm / 29.0));
    return 1.9 * (1.0 - ny * ny);
  }

  mmToWorld(xMm, yMm, zMm) {
    // True right-handed chirality: dirSign = -1 (Body on LEFT -X, Headstock on RIGHT +X, 6E/Upper Horn on TOP +Y)
    const dirSign = this.leftHand ? 1 : -1;
    return [dirSign * (xMm - ORIGIN_MM) * MM, yMm * MM, zMm * MM];
  }

  wxFromMm(xMm) {
    const dirSign = this.leftHand ? 1 : -1;
    return dirSign * (xMm - ORIGIN_MM) * MM;
  }

  fretCoordMm(sIdx, fCont) {
    if (fCont <= 0) {
      const xMm = Math.max(-18.0, fCont * 10.0);
      return { xMm, yMm: this.strYMm(sIdx, 0) };
    }
    const clamped = Math.min(this.frets, fCont);
    const lo = Math.floor(clamped);
    const hi = Math.min(this.frets, lo + 1);
    const frac = clamped - lo;
    const xLo = lo === 0 ? 0 : this.pressMm(lo);
    const xHi = hi === 0 ? 0 : this.pressMm(hi);
    const xMm = xLo + (xHi - xLo) * frac;
    return { xMm, yMm: this.strYMm(sIdx, xMm) };
  }

  _initGL() {
    const gl = this.gl;
    this.shadowProg = createProgram(gl, SHADOW_VS, SHADOW_FS);
    this.mainProg = createProgram(gl, MAIN_VS, MAIN_FS);

    this.uShadow = {
      uLightVP: gl.getUniformLocation(this.shadowProg, "uLightVP"),
    };
    this.uMain = {
      uVP: gl.getUniformLocation(this.mainProg, "uVP"),
      uLightVP: gl.getUniformLocation(this.mainProg, "uLightVP"),
      uShadowMap: gl.getUniformLocation(this.mainProg, "uShadowMap"),
      uCamPos: gl.getUniformLocation(this.mainProg, "uCamPos"),
      uKeyDir: gl.getUniformLocation(this.mainProg, "uKeyDir"),
      uWoodMode: gl.getUniformLocation(this.mainProg, "uWoodMode"),
      uMaxFrets: gl.getUniformLocation(this.mainProg, "uMaxFrets"),
      uContacts: gl.getUniformLocation(this.mainProg, "uContacts"),
      uFretWx: gl.getUniformLocation(this.mainProg, "uFretWx"),
      uActiveFretMask: gl.getUniformLocation(this.mainProg, "uActiveFretMask"),
      uPassAlpha: gl.getUniformLocation(this.mainProg, "uPassAlpha"),
    };

    // 2048x2048 Depth Texture Shadow Map (NEAREST required for WebGL2 non-compare depth textures)
    this.shadowSize = 2048;
    this.shadowTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.DEPTH_COMPONENT24,
      this.shadowSize,
      this.shadowSize,
      0,
      gl.DEPTH_COMPONENT,
      gl.UNSIGNED_INT,
      null
    );
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this.shadowFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.shadowTex, 0);
    gl.drawBuffers([gl.NONE]);
    gl.readBuffer(gl.NONE);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    const makeVao = () => {
      const vao = gl.createVertexArray();
      const vbo = gl.createBuffer();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      const stride = 11 * 4;
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 12);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 3, gl.FLOAT, false, stride, 24);
      gl.enableVertexAttribArray(3);
      gl.vertexAttribPointer(3, 2, gl.FLOAT, false, stride, 36);
      gl.bindVertexArray(null);
      return { vao, vbo };
    };
    this.staticBuf = makeVao();
    this.dynBuf = makeVao();
    this.auraBuf = makeVao();
    this.staticBuilder = new MeshBuilder();
    this.dynBuilder = new MeshBuilder();
    this.auraBuilder = new MeshBuilder();
  }

  _bindGestures() {
    this.glCanvas.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 && e.button !== 1) return;
      this.glCanvas.setPointerCapture(e.pointerId);
      this._drag = {
        id: e.pointerId,
        x: e.clientX,
        y: e.clientY,
        pan: e.shiftKey || e.button === 1,
        tilt0: this.tiltDeg,
        yaw0: this.yawDeg,
        panX0: this.panX,
        panY0: this.panY,
      };
    });
    this.glCanvas.addEventListener("pointermove", (e) => {
      if (!this._drag || this._drag.id !== e.pointerId) return;
      const dx = e.clientX - this._drag.x;
      const dy = e.clientY - this._drag.y;
      if (this._drag.pan) {
        this.panX = Math.max(-420, Math.min(420, this._drag.panX0 + dx * 1.4));
        this.panY = Math.max(-220, Math.min(220, this._drag.panY0 + dy * 1.4));
      } else {
        this.yawDeg = Math.max(-55, Math.min(55, this._drag.yaw0 + dx * 0.28));
        this.tiltDeg = Math.max(0, Math.min(72, this._drag.tilt0 - dy * 0.28));
      }
      if (this.onCameraChange) this.onCameraChange(this.getCameraState());
      if (this.lastData) this.render(this.lastData);
    });
    const end = (e) => {
      if (this._drag && this._drag.id === e.pointerId) this._drag = null;
    };
    this.glCanvas.addEventListener("pointerup", end);
    this.glCanvas.addEventListener("pointercancel", end);
    this.glCanvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.zoom = Math.max(0.65, Math.min(2.6, this.zoom * (e.deltaY < 0 ? 1.08 : 0.92)));
        if (this.onCameraChange) this.onCameraChange(this.getCameraState());
        if (this.lastData) this.render(this.lastData);
      },
      { passive: false }
    );
  }

  getCameraState() {
    return {
      tiltDeg: Math.round(this.tiltDeg),
      yawDeg: Math.round(this.yawDeg),
      zoom: this.zoom,
    };
  }

  setCameraPreset(preset) {
    const s = this.leftHand ? 1 : -1;
    if (preset === "2d") {
      this.tiltDeg = 0; this.yawDeg = 0; this.zoom = this.compact ? 1.25 : 1.02;
    } else if (preset === "player") {
      this.tiltDeg = this.compact ? 26 : 28; this.yawDeg = 6 * s; this.zoom = this.compact ? 1.65 : 1.06;
    } else if (preset === "deep") {
      this.tiltDeg = 56; this.yawDeg = 16 * s; this.zoom = this.compact ? 1.72 : 1.12;
    } else {
      this.tiltDeg = 38; this.yawDeg = 10 * s; this.zoom = this.compact ? 1.62 : 1.04;
    }
    this.panX = 0; this.panY = 0;
    if (this.onCameraChange) this.onCameraChange(this.getCameraState());
    if (this.lastData) this.render(this.lastData);
  }

  adjustZoom(delta) {
    this.zoom = Math.max(0.65, Math.min(2.6, this.zoom + delta));
    if (this.onCameraChange) this.onCameraChange(this.getCameraState());
    if (this.lastData) this.render(this.lastData);
  }

  _rebuildStaticGuitarMesh() {
    const woodKey = this.wood === "maple" ? "maple" : "ebony";
    const effCapo = Math.max(0, Math.min(12, Number(this.capoFret) || 0));
    const key = `${this.guitarType}_${woodKey}_${this.leftHand}_${this.frets}_${effCapo}`;
    if (this._staticKey === key) return;
    this._staticKey = key;

    const m = this.staticBuilder;
    m.reset();
    const dirSign = this.leftHand ? 1 : -1;
    const isAcoustic = this.guitarType === "acoustic";
    const quadDir = (p1, p2, p3, p4, col, matId, matParam = 0) =>
      dirSign > 0
        ? m.quad(p1, p2, p3, p4, col, matId, matParam)
        : m.quad(p4, p3, p2, p1, col, matId, matParam);

    const fbPal = woodKey === "maple"
      ? {
          board: [0.83, 0.69, 0.44],
          binding: [0.64, 0.45, 0.24],
          dot: [0.09, 0.09, 0.11],
          inlay: [0.12, 0.12, 0.14],
          side: [0.76, 0.61, 0.36],
        }
      : {
          board: [0.11, 0.11, 0.13],
          binding: [0.90, 0.85, 0.74],
          dot: [0.08, 0.08, 0.10],
          inlay: [0.88, 0.90, 0.94],
          side: [0.36, 0.20, 0.11],
        };

    const nutCol = [0.95, 0.92, 0.84];
    const fretCol = [0.84, 0.86, 0.89];
    const chromeCol = [0.82, 0.84, 0.88];
    const ptW = (xMm, yMm, zMm) => this.mmToWorld(xMm, yMm, zMm);

    const xEndMm = this.fretMm(this.frets) + 5.5;

    // ------------------------------------------------------------------------
    // A. PRECISION NECK ASSEMBLY (Exact 43 mm -> 56.8+ mm taper, curved C-back, 24F)
    // ------------------------------------------------------------------------
    const nx = 38, ny = 10;
    for (let i = 0; i < nx; i++) {
      const x0 = (i / nx) * xEndMm;
      const x1 = ((i + 1) / nx) * xEndMm;
      const hw0 = this.halfNeckMm(x0);
      const hw1 = this.halfNeckMm(x1);
      for (let j = 0; j < ny; j++) {
        const v0 = -1 + (2 * j) / ny;
        const v1 = -1 + (2 * (j + 1)) / ny;
        const y00 = v0 * hw0, y01 = v1 * hw0;
        const y10 = v0 * hw1, y11 = v1 * hw1;
        const p00 = ptW(x0, y00, this.archZMm(y00));
        const p01 = ptW(x0, y01, this.archZMm(y01));
        const p10 = ptW(x1, y10, this.archZMm(y10));
        const p11 = ptW(x1, y11, this.archZMm(y11));
        const nrm = (y) => v3Norm([0, (3.8 * y) / (29 * 29), 1]);
        m.tri(p00, nrm(y00), p10, nrm(y10), p11, nrm(y11), fbPal.board, 0.0);
        m.tri(p00, nrm(y00), p11, nrm(y11), p01, nrm(y01), fbPal.board, 0.0);
      }

      // Fretboard edge binding (4.8 mm thick)
      const zE0 = this.archZMm(hw0), zE1 = this.archZMm(hw1);
      quadDir(
        ptW(x0, -hw0, zE0 - 4.8), ptW(x1, -hw1, zE1 - 4.8),
        ptW(x1, -hw1, zE1), ptW(x0, -hw0, zE0),
        fbPal.binding, 2.0
      );
      quadDir(
        ptW(x1, hw1, zE1 - 4.8), ptW(x0, hw0, zE0 - 4.8),
        ptW(x0, hw0, zE0), ptW(x1, hw1, zE1),
        fbPal.binding, 2.0
      );
    }

    // Rounded fretboard butt cap at xEndMm
    {
      const hwE = this.halfNeckMm(xEndMm);
      for (let j = 0; j < ny; j++) {
        const v0 = -1 + (2 * j) / ny, v1 = -1 + (2 * (j + 1)) / ny;
        const y0 = v0 * hwE, y1 = v1 * hwE;
        quadDir(
          ptW(xEndMm, y0, this.archZMm(y0) - 4.8), ptW(xEndMm, y1, this.archZMm(y1) - 4.8),
          ptW(xEndMm, y1, this.archZMm(y1)), ptW(xEndMm, y0, this.archZMm(y0)),
          fbPal.binding, 2.0
        );
      }
    }

    // Smooth curved C-Profile Neck Shaft & Heel behind fretboard (z < -4.8 mm)
    {
      const backCol = woodKey === "maple" || !isAcoustic ? [0.76, 0.59, 0.36] : [0.34, 0.17, 0.09];
      const shaftSegs = 22;
      const profSegs = 10;
      const xJoin = isAcoustic ? 359.3 : 395.0;
      for (let i = 0; i < shaftSegs; i++) {
        const x0 = (i / shaftSegs) * xJoin;
        const x1 = ((i + 1) / shaftSegs) * xJoin;
        const depthAt = (x) => {
          const t = Math.max(0, Math.min(1, x / xJoin));
          const heelFlare = x > xJoin - 55 ? Math.pow((x - (xJoin - 55)) / 55, 2) * 14.0 : 0;
          return 18.0 + 3.2 * t + heelFlare;
        };
        const hw0 = this.halfNeckMm(x0), hw1 = this.halfNeckMm(x1);
        const d0 = depthAt(x0), d1 = depthAt(x1);
        for (let j = 0; j < profSegs; j++) {
          const a0 = (j / profSegs) * Math.PI;
          const a1 = ((j + 1) / profSegs) * Math.PI;
          const mkPt = (x, hw, d, a) => {
            const y = Math.cos(a) * hw;
            const z = -4.6 - Math.sin(a) * d;
            const nrm = v3Norm([0, Math.cos(a) * dirSign * dirSign, -Math.sin(a) * (hw / Math.max(10, d))]);
            return { p: ptW(x, y, z), n: nrm };
          };
          const q00 = mkPt(x0, hw0, d0, a0), q01 = mkPt(x0, hw0, d0, a1);
          const q10 = mkPt(x1, hw1, d1, a0), q11 = mkPt(x1, hw1, d1, a1);
          m.tri(q00.p, q00.n, q10.p, q10.n, q11.p, q11.n, backCol, 2.0, 0.2);
          m.tri(q00.p, q00.n, q11.p, q11.n, q01.p, q01.n, backCol, 2.0, 0.2);
        }
      }
    }

    // Side position dots along top bass (+Y) binding (matching upright real guitar)
    const singleInlays = [3, 5, 7, 9, 15, 17, 19, 21].filter((f) => f <= this.frets);
    const doubleInlays = [12, 24].filter((f) => f <= this.frets);
    singleInlays.forEach((f) => {
      const xm = (this.fretMm(f - 1) + this.fretMm(f)) * 0.5;
      const hw = this.halfNeckMm(xm);
      m.ellipsoid(ptW(xm, hw + 0.35, this.archZMm(hw) - 2.4), 1.4 * MM, 0.45 * MM, 1.4 * MM, 6, 8, fbPal.dot, 2.0);
    });
    doubleInlays.forEach((f) => {
      const xm = (this.fretMm(f - 1) + this.fretMm(f)) * 0.5;
      const hw = this.halfNeckMm(xm);
      [-2.8, 2.8].forEach((dx) => {
        m.ellipsoid(ptW(xm + dx, hw + 0.35, this.archZMm(hw) - 2.4), 1.3 * MM, 0.45 * MM, 1.3 * MM, 6, 8, fbPal.dot, 2.0);
      });
    });

    // Slotted 3D Bone Nut (x = -3.4 .. 0 mm)
    {
      const x0 = this.wxFromMm(-3.4), x1 = this.wxFromMm(0);
      m.box(
        Math.min(x0, x1), Math.max(x0, x1),
        -NUT_HALF_MM * MM, NUT_HALF_MM * MM,
        -0.5 * MM, 3.6 * MM,
        nutCol, 2.0
      );
    }

    // Arched 3D Metallic Fretwires
    for (let f = 1; f <= this.frets; f++) {
      const xf = this.fretMm(f);
      const hw = this.halfNeckMm(xf);
      const rings = [];
      for (let k = 0; k <= 8; k++) {
        const yy = -hw + (2 * hw * k) / 8;
        rings.push({ p: ptW(xf, yy, this.archZMm(yy) + 0.65), r: 0.72 * MM, rxScale: 1.0, rzScale: 0.9 });
      }
      m.splineTube(rings, 6, () => fretCol, 1.0, 0.0, 1.0, 1.0, true);
    }

    // Pearloid / Dark Dot Inlays (matching Custom 24 / Acoustic dot placement, plus 24F double dot)
    singleInlays.forEach((f) => {
      const xm = (this.fretMm(f - 1) + this.fretMm(f)) * 0.5;
      const r = (f >= 15 ? 2.4 : 2.9) * MM;
      m.ellipsoid(ptW(xm, 0, this.archZMm(0) + 0.08), r, r, 0.35 * MM, 5, 10, fbPal.inlay, 2.0);
    });
    doubleInlays.forEach((f) => {
      const xm = (this.fretMm(f - 1) + this.fretMm(f)) * 0.5;
      const r = (f >= 24 ? 2.1 : 2.6) * MM;
      const ySpread = this.halfNeckMm(xm) * 0.44;
      [-ySpread, ySpread].forEach((yy) => {
        m.ellipsoid(ptW(xm, yy, this.archZMm(yy) + 0.08), r, r, 0.35 * MM, 5, 10, fbPal.inlay, 2.0);
      });
    });

    // 3D Capo Bar (when effCapo > 0; clamp arm on +Y bass edge so -Y hand side stays clear)
    if (effCapo > 0 && effCapo <= this.frets) {
      const xCapoMm = this.pressMm(effCapo);
      const hwC = this.halfNeckMm(xCapoMm) + 2.0;
      const x0 = this.wxFromMm(xCapoMm - 3.2), x1 = this.wxFromMm(xCapoMm + 3.2);
      const loX = Math.min(x0, x1), hiX = Math.max(x0, x1);
      const padCol = [0.10, 0.11, 0.13];
      const barCol = [0.22, 0.25, 0.30];
      m.box(loX, hiX, -hwC * MM, hwC * MM, 2.8 * MM, 5.2 * MM, padCol, 2.0);
      m.box(loX - 0.5 * MM, hiX + 0.5 * MM, -(hwC + 1.0) * MM, (hwC + 1.0) * MM, 5.0 * MM, 8.2 * MM, barCol, 1.0, 0.6);
      m.box(loX, hiX, (hwC - 1.5) * MM, (hwC + 4.0) * MM, -1.5 * MM, 8.2 * MM, chromeCol, 1.0, 0.6);
      m.ellipsoid(ptW(xCapoMm, -(hwC + 2.8), 5.6), 3.6 * MM, 3.6 * MM, 2.8 * MM, 6, 10, barCol, 1.0, 0.6);
    }

    // ------------------------------------------------------------------------
    // B. MODEL-SPECIFIC HEADSTOCK, BODY, PICKUPS/SOUNDHOLE & BRIDGE
    // ------------------------------------------------------------------------
    if (isAcoustic) {
      this._buildAcousticAssembly(m, ptW, dirSign, chromeCol, nutCol);
    } else {
      this._buildStratocasterAssembly(m, ptW, dirSign, chromeCol, woodKey);
    }

    const gl = this.gl;
    const verts = m.toFloat32();
    this._staticVertCount = verts.length / 11;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.staticBuf.vbo);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
  }

  /**
   * Multi-angle realistic sealed die-cast tuning machine (ported from Guitar Scale Tuner v2.7.1).
   * Local orthonormal frame centered at string post on the front headstock face (lz = 0):
   *   lx = along edge toward worm-gear offset side
   *   ly = outward perpendicular to headstock wood edge toward tuning button
   *   lz = upward along front headstock face normal (back face = -woodThickMm)
   */
  _buildTuningMachine3D(m, cfg) {
    const {
      originFn,
      nrmFn,
      woodThickMm = 14.0,
      wormOffsetMm = 4.2,
      edgeDistMm = 12.2,
      postHeightMm = 8.4,
      isWound = false,
      isBass = false,
      twistRad = 0.0,
      chromeCol = [0.84, 0.86, 0.90],
    } = cfg;

    const sW = isBass ? 1.24 : 1.0;
    const sP = isBass ? 1.28 : 1.0;
    const satinChrome = [0.74, 0.77, 0.82];
    const darkBore = [0.08, 0.10, 0.13];

    const revLatheZ = (cx, cy, prof, segs, col, matId, matParam) => {
      for (let i = 0; i < prof.length - 1; i++) {
        const aPt = prof[i], bPt = prof[i + 1];
        const dz = bPt.z - aPt.z;
        const dr = bPt.r - aPt.r;
        const len = Math.hypot(dr, dz) || 1;
        const nr = dz / len;
        const nz = -dr / len;
        for (let j = 0; j < segs; j++) {
          const ang0 = (j / segs) * Math.PI * 2;
          const ang1 = ((j + 1) / segs) * Math.PI * 2;
          const c0 = Math.cos(ang0), s0 = Math.sin(ang0);
          const c1 = Math.cos(ang1), s1 = Math.sin(ang1);
          const p00 = originFn(cx + aPt.r * c0, cy + aPt.r * s0, aPt.z);
          const p01 = originFn(cx + aPt.r * c1, cy + aPt.r * s1, aPt.z);
          const p10 = originFn(cx + bPt.r * c0, cy + bPt.r * s0, bPt.z);
          const p11 = originFn(cx + bPt.r * c1, cy + bPt.r * s1, bPt.z);
          const n0 = nrmFn(nr * c0, nr * s0, nz);
          const n1 = nrmFn(nr * c1, nr * s1, nz);
          m.tri(p00, n0, p01, n1, p11, n1, col, matId, matParam);
          m.tri(p00, n0, p11, n1, p10, n0, col, matId, matParam);
        }
      }
    };

    const revLatheY = (cx, cz, prof, segs, col, matId, matParam) => {
      for (let i = 0; i < prof.length - 1; i++) {
        const aPt = prof[i], bPt = prof[i + 1];
        const dy = bPt.y - aPt.y;
        const dr = bPt.r - aPt.r;
        const len = Math.hypot(dr, dy) || 1;
        const nr = dy / len;
        const ny = -dr / len;
        for (let j = 0; j < segs; j++) {
          const ang0 = (j / segs) * Math.PI * 2;
          const ang1 = ((j + 1) / segs) * Math.PI * 2;
          const c0 = Math.cos(ang0), s0 = Math.sin(ang0);
          const c1 = Math.cos(ang1), s1 = Math.sin(ang1);
          const p00 = originFn(cx + aPt.r * c0, aPt.y, cz + aPt.r * s0);
          const p01 = originFn(cx + aPt.r * c1, aPt.y, cz + aPt.r * s1);
          const p10 = originFn(cx + bPt.r * c0, bPt.y, cz + bPt.r * s0);
          const p11 = originFn(cx + bPt.r * c1, bPt.y, cz + bPt.r * s1);
          const n0 = nrmFn(nr * c0, ny, nr * s0);
          const n1 = nrmFn(nr * c1, ny, nr * s1);
          m.tri(p00, n0, p10, n0, p11, n1, col, matId, matParam);
          m.tri(p00, n0, p11, n1, p01, n1, col, matId, matParam);
        }
      }
    };

    const diskLocalZ = (cx, cy, z, rIn, rOut, segs, col, matId, matParam, upSign = 1) => {
      const nTop = nrmFn(0, 0, upSign);
      for (let j = 0; j < segs; j++) {
        const a0 = (j / segs) * Math.PI * 2;
        const a1 = ((j + 1) / segs) * Math.PI * 2;
        const c0 = Math.cos(a0), s0 = Math.sin(a0);
        const c1 = Math.cos(a1), s1 = Math.sin(a1);
        const i0 = originFn(cx + rIn * c0, cy + rIn * s0, z);
        const i1 = originFn(cx + rIn * c1, cy + rIn * s1, z);
        const o0 = originFn(cx + rOut * c0, cy + rOut * s0, z);
        const o1 = originFn(cx + rOut * c1, cy + rOut * s1, z);
        if (upSign >= 0) {
          m.tri(i0, nTop, o0, nTop, o1, nTop, col, matId, matParam);
          m.tri(i0, nTop, o1, nTop, i1, nTop, col, matId, matParam);
        } else {
          m.tri(i0, nTop, o1, nTop, o0, nTop, col, matId, matParam);
          m.tri(i0, nTop, i1, nTop, o1, nTop, col, matId, matParam);
        }
      }
    };

    // 1) Beveled Front Face Washer (lz = 0.02 .. 0.56 mm)
    revLatheZ(0, 0, [
      { z: 0.02, r: 6.55 * sW },
      { z: 0.36, r: 6.55 * sW },
      { z: 0.56, r: 6.05 * sW },
      { z: 0.56, r: 5.05 * sW },
    ], 16, chromeCol, 1.0, 0.6);

    // 2) 6-Flat Threaded Hex Bushing Nut (lz = 0.55 .. 2.32 mm) + Dark Recessed Inner Bore Ring
    const hexR = 5.45 * sW;
    const hexTopR = 4.55 * sW;
    const nUp = nrmFn(0, 0, 1);
    for (let f = 0; f < 6; f++) {
      const a0 = (f / 6) * Math.PI * 2 + Math.PI / 6;
      const a1 = ((f + 1) / 6) * Math.PI * 2 + Math.PI / 6;
      const c0 = Math.cos(a0), s0 = Math.sin(a0);
      const c1 = Math.cos(a1), s1 = Math.sin(a1);
      const aMid = 0.5 * (a0 + a1);
      const nFlat = nrmFn(Math.cos(aMid), Math.sin(aMid), 0);
      const nCham = nrmFn(Math.cos(aMid) * 0.72, Math.sin(aMid) * 0.72, 0.69);

      const b0 = originFn(hexR * c0, hexR * s0, 0.55);
      const b1 = originFn(hexR * c1, hexR * s1, 0.55);
      const t0 = originFn(hexR * c0, hexR * s0, 2.05);
      const t1 = originFn(hexR * c1, hexR * s1, 2.05);
      m.tri(b0, nFlat, b1, nFlat, t1, nFlat, chromeCol, 1.0, 0.6);
      m.tri(b0, nFlat, t1, nFlat, t0, nFlat, chromeCol, 1.0, 0.6);

      const k0 = originFn(hexTopR * c0, hexTopR * s0, 2.32);
      const k1 = originFn(hexTopR * c1, hexTopR * s1, 2.32);
      m.tri(t0, nCham, t1, nCham, k1, nCham, chromeCol, 1.0, 0.6);
      m.tri(t0, nCham, k1, nCham, k0, nCham, chromeCol, 1.0, 0.6);

      const rBoreIn = 3.02 * sP;
      const i0 = originFn(rBoreIn * c0, rBoreIn * s0, 2.32);
      const i1 = originFn(rBoreIn * c1, rBoreIn * s1, 2.32);
      m.tri(i0, nUp, k0, nUp, k1, nUp, darkBore, 2.0, 0.0);
      m.tri(i0, nUp, k1, nUp, i1, nUp, darkBore, 2.0, 0.0);
    }
    diskLocalZ(0, 0, 2.33, 3.02 * sP, 4.45 * sW, 14, darkBore, 2.0, 0.0, 1);

    // 3) Hourglass-Waisted Capstan String Post (lz = 2.20 .. postHeightMm) + Cross-Drilled String Eye
    const h = postHeightMm;
    revLatheZ(0, 0, [
      { z: 2.20, r: 2.98 * sP },
      { z: 3.15, r: 2.98 * sP },
      { z: 3.75, r: 2.50 * sP },
      { z: 4.95, r: 2.26 * sP },
      { z: 6.10, r: 2.82 * sP },
      { z: Math.max(6.45, h - 0.55), r: 2.98 * sP },
      { z: h - 0.14, r: 2.58 * sP },
      { z: h, r: 1.55 * sP },
      { z: h + 0.12, r: 0.02 },
    ], 14, chromeCol, 1.0, 0.6);

    [-1, 1].forEach((side) => {
      const eyX = side * 2.52 * sP;
      const eyZ = Math.min(h - 1.2, 6.1);
      const eyeR = 0.68 * sP;
      const nEye = nrmFn(side, 0, 0);
      for (let j = 0; j < 8; j++) {
        const a0 = (j / 8) * Math.PI * 2;
        const a1 = ((j + 1) / 8) * Math.PI * 2;
        m.tri(
          originFn(eyX, 0, eyZ), nEye,
          originFn(eyX, eyeR * Math.cos(a0), eyZ + eyeR * Math.sin(a0)), nEye,
          originFn(eyX, eyeR * Math.cos(a1), eyZ + eyeR * Math.sin(a1)), nEye,
          [0.03, 0.04, 0.06], 6.0, 0.0
        );
      }
    });

    // 4) 3D Helical Coiled String Turns (2.75 turns wrapped around hourglass waist)
    const wrapCol = isWound ? [0.74, 0.66, 0.54] : [0.88, 0.90, 0.94];
    const wrapR = (isBass ? 3.85 : 2.62);
    const strR = (isBass ? 0.98 : (isWound ? 0.56 : 0.36)) * MM;
    const helixRings = [];
    const hPts = 22;
    for (let i = 0; i <= hPts; i++) {
      const u = i / hPts;
      const ang = u * Math.PI * 2 * 2.75;
      const hz = 6.0 - u * 1.65;
      helixRings.push({ p: originFn(Math.cos(ang) * wrapR, Math.sin(ang) * wrapR, hz), r: strR });
    }
    m.splineTube(helixRings, 6, () => wrapCol, 1.0, isWound ? 0.3 : 0.0, 1.0, 1.0, false);

    // 5) Rear Sealed Die-Cast Gear Housing (strictly behind back face: lz <= -woodThickMm)
    const zBack = -woodThickMm;
    const zGearBot = zBack - 8.4;
    const gbCx = wormOffsetMm * 0.48;
    const gbCy = 0.2;
    const gbRx = 6.8 * sW;
    const gbRy = 6.2 * sW;
    const gbSegs = 12;
    for (let j = 0; j < gbSegs; j++) {
      const a0 = (j / gbSegs) * Math.PI * 2;
      const a1 = ((j + 1) / gbSegs) * Math.PI * 2;
      const c0 = Math.cos(a0), s0 = Math.sin(a0);
      const c1 = Math.cos(a1), s1 = Math.sin(a1);
      const pT0 = originFn(gbCx + gbRx * c0, gbCy + gbRy * s0, zBack);
      const pT1 = originFn(gbCx + gbRx * c1, gbCy + gbRy * s1, zBack);
      const pM0 = originFn(gbCx + gbRx * c0, gbCy + gbRy * s0, zGearBot + 1.0);
      const pM1 = originFn(gbCx + gbRx * c1, gbCy + gbRy * s1, zGearBot + 1.0);
      const pB0 = originFn(gbCx + gbRx * 0.84 * c0, gbCy + gbRy * 0.84 * s0, zGearBot);
      const pB1 = originFn(gbCx + gbRx * 0.84 * c1, gbCy + gbRy * 0.84 * s1, zGearBot);
      const n0 = nrmFn(c0, s0, 0);
      const n1 = nrmFn(c1, s1, 0);
      const nb0 = nrmFn(c0 * 0.65, s0 * 0.65, -0.76);
      const nb1 = nrmFn(c1 * 0.65, s1 * 0.65, -0.76);
      m.tri(pT0, n0, pM0, n0, pM1, n1, satinChrome, 1.0, 0.6);
      m.tri(pT0, n0, pM1, n1, pT1, n1, satinChrome, 1.0, 0.6);
      m.tri(pM0, nb0, pB0, nb0, pB1, nb1, satinChrome, 1.0, 0.6);
      m.tri(pM0, nb0, pB1, nb1, pM1, nb1, satinChrome, 1.0, 0.6);
    }
    diskLocalZ(gbCx, gbCy, zGearBot, 0.02, gbRx * 0.84, gbSegs, satinChrome, 1.0, 0.6, -1);

    const zWorm = zBack - 4.5;
    const wX = wormOffsetMm;
    revLatheY(wX, zWorm, [
      { y: -3.5, r: 0.02 },
      { y: -3.5, r: 2.95 * sW },
      { y: -2.2, r: 3.15 * sW },
      { y: edgeDistMm + 0.6, r: 3.15 * sW },
      { y: edgeDistMm + 0.6, r: 2.95 * sW },
    ], 12, satinChrome, 1.0, 0.6);

    // 6) Stepped Conical Worm Collar Ferrule & Exposed Worm Shaft
    revLatheY(wX, zWorm, [
      { y: edgeDistMm + 0.4, r: 3.05 * sW },
      { y: edgeDistMm + 1.8, r: 2.75 * sW },
      { y: edgeDistMm + 3.4, r: 2.15 * sW },
      { y: edgeDistMm + 3.2, r: 1.55 * sW },
      { y: edgeDistMm + 7.2, r: 1.55 * sW },
      { y: edgeDistMm + 6.6, r: 2.35 * sW },
      { y: edgeDistMm + 8.4, r: 2.35 * sW },
    ], 12, chromeCol, 1.0, 0.6);

    // 7) 3D Biconvex Doubly-Curved Sculpted Tuner Button (rotated by twistRad around +ly worm shaft)
    const btnBaseY = edgeDistMm + 8.2;
    const btnLen = isBass ? 14.8 : 10.6;
    const ct = Math.cos(twistRad), st = Math.sin(twistRad);
    const mapBtn = (bu, bv, bw) => originFn(
      wX + bu * ct + bw * st,
      btnBaseY + bv,
      zWorm - bu * st + bw * ct
    );
    const mapBtnN = (nu, nv, nw) => nrmFn(
      nu * ct + nw * st,
      nv,
      -nu * st + nw * ct
    );

    const halfW = (t) => {
      if (isBass) {
        if (t < 0.32) {
          const k = t / 0.32;
          return 2.8 + 1.4 * k;
        }
        const k = (t - 0.32) / 0.68;
        const lobe = Math.sin(k * Math.PI);
        const shoulder = Math.sin(k * Math.PI * 2.0) * 0.9;
        return 4.2 + lobe * 7.0 + Math.max(0, shoulder);
      }
      if (t < 0.25) {
        const k = t / 0.25;
        return 3.4 + 2.0 * (k * k * (3 - 2 * k));
      }
      const k = (t - 0.25) / 0.75;
      return 5.4 + 2.8 * Math.sin(Math.pow(k, 0.72) * Math.PI * 0.85) * (1.0 - 0.12 * Math.pow(k, 4));
    };
    const halfT = (t) => {
      if (isBass) {
        return 1.85 * Math.sin(Math.max(0.08, Math.min(0.98, 0.12 + t * 0.84)) * Math.PI) * 0.65 + 0.72;
      }
      const dome = Math.sin(Math.max(0.05, Math.min(0.96, t)) * Math.PI);
      return 1.15 + 1.30 * dome;
    };

    const vSlices = 6;
    const uSegs = 16;
    const rings = [];
    for (let i = 0; i <= vSlices; i++) {
      const t = i / vSlices;
      const bv = t * btnLen;
      const wNow = i === vSlices ? halfW(0.98) * 0.42 : halfW(t);
      const tNow = i === vSlices ? halfT(0.98) * 0.45 : halfT(t);
      const ring = [];
      for (let j = 0; j < uSegs; j++) {
        const ang = (j / uSegs) * Math.PI * 2;
        const ca = Math.cos(ang), sa = Math.sin(ang);
        const bu = wNow * ca;
        const bw = tNow * sa;
        const nv = i === 0 ? -0.35 : (i === vSlices ? 0.65 : (t - 0.52) * 0.55);
        ring.push({
          p: mapBtn(bu, bv, bw),
          n: mapBtnN(ca / Math.max(1.5, wNow), nv, sa / Math.max(0.9, tNow)),
        });
      }
      rings.push(ring);
    }
    for (let i = 0; i < vSlices; i++) {
      const rA = rings[i], rB = rings[i + 1];
      for (let j = 0; j < uSegs; j++) {
        const j1 = (j + 1) % uSegs;
        m.tri(rA[j].p, rA[j].n, rB[j].p, rB[j].n, rB[j1].p, rB[j1].n, chromeCol, 1.0, 0.6);
        m.tri(rA[j].p, rA[j].n, rB[j1].p, rB[j1].n, rA[j1].p, rA[j1].n, chromeCol, 1.0, 0.6);
      }
    }
    const capIn = mapBtn(0, -0.3, 0);
    const nCapIn = mapBtnN(0, -1, 0);
    const capOut = mapBtn(0, btnLen + 0.45, 0);
    const nCapOut = mapBtnN(0, 1, 0);
    for (let j = 0; j < uSegs; j++) {
      const j1 = (j + 1) % uSegs;
      m.tri(capIn, nCapIn, rings[0][j1].p, rings[0][j1].n, rings[0][j].p, rings[0][j].n, chromeCol, 1.0, 0.6);
      m.tri(capOut, nCapOut, rings[vSlices][j].p, rings[vSlices][j].n, rings[vSlices][j1].p, rings[vSlices][j1].n, chromeCol, 1.0, 0.6);
    }

    m.ellipsoid(mapBtn(0, btnLen + 0.45, 0), 1.25 * MM, 1.25 * MM, 0.85 * MM, 5, 8, satinChrome, 1.0, 0.6);
  }

  /**
   * Model A: Upright Boutique Custom-24 Electric Guitar (ported from Guitar Scale Tuner v2.7.1)
   * +Y (top)    = 6E bass side (6-in-line tuners & long upper strap horn)
   * -Y (bottom) = 1e treble side (headstock curve, deep 24F cutaway, knobs & jack)
   */
  _buildStratocasterAssembly(m, ptW, dirSign, chromeCol, woodKey) {
    const hsCol = woodKey === "maple" ? [0.83, 0.68, 0.43] : [0.79, 0.62, 0.38];
    const hsSideCol = [0.66, 0.49, 0.29];
    const bodyCol = [0.43, 0.49, 0.46]; // Metallic sage-silver
    const bodySideCol = [0.27, 0.32, 0.30];
    const pgCol = [0.86, 0.87, 0.88]; // Cool-white 3-ply pickguard
    const pgBlackCol = [0.10, 0.11, 0.13];
    const pickupCol = [0.97, 0.96, 0.92];
    const pickupBezelCol = [0.42, 0.44, 0.46];
    const poleCol = [0.28, 0.30, 0.34];

    const pushCubic2D = (pts, p0, p1, p2, p3, steps) => {
      for (let i = 1; i <= steps; i++) {
        const t = i / steps;
        const it = 1 - t;
        const b0 = it * it * it;
        const b1 = 3 * it * it * t;
        const b2 = 3 * it * t * t;
        const b3 = t * t * t;
        pts.push([
          b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
          b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1],
        ]);
      }
    };

    // 1. Seamless C1-Continuous Curved CNC Scoop, Rounded Neck-Volute Back & Walnut Teardrop Plug (-3.4 .. -26.0 mm)
    const zPegTop = -6.8;
    const zPegBot = -20.8; // Exact 14.0 mm electric headstock thickness
    const xScoopStart = -3.4;
    const xScoopEnd = -26.0;
    const scoopLen = xScoopStart - xScoopEnd; // 22.6 mm

    // Upright: -Y bottom = treble (-21.5 -> -26.0), +Y top = bass (+21.5 -> +32.7)
    const yTrebScoop = (u) => -21.5 - 4.5 * (u * u);
    const yBassScoop = (u) => 21.5 + 11.2 * (u * u * (2.0 - u));
    const zScoopTop = (u, y) => {
      const zNutArch = this.archZMm(y) * 0.55;
      return zPegTop + (zNutArch - zPegTop) * (1.0 - Math.sin(u * Math.PI * 0.5));
    };
    const scoopTopNorm = (u, y) => {
      const du = 0.01;
      const dy = 0.5;
      const u0 = Math.max(0, u - du), u1 = Math.min(1, u + du);
      const dzdx = (zScoopTop(u1, y) - zScoopTop(u0, y)) / (-(u1 - u0) * scoopLen);
      const dzdy = (zScoopTop(u, y + dy) - zScoopTop(u, y - dy)) / (2 * dy);
      return v3Norm([-dzdx * dirSign, -dzdy, 1.0]);
    };

    const scNx = 14, scNy = 10;
    for (let i = 0; i < scNx; i++) {
      const u0 = i / scNx, u1 = (i + 1) / scNx;
      const x0 = xScoopStart - u0 * scoopLen;
      const x1 = xScoopStart - u1 * scoopLen;
      const yt0 = yTrebScoop(u0), yb0 = yBassScoop(u0);
      const yt1 = yTrebScoop(u1), yb1 = yBassScoop(u1);

      for (let j = 0; j < scNy; j++) {
        const v0 = j / scNy, v1 = (j + 1) / scNy;
        const y00 = yt0 + (yb0 - yt0) * v0;
        const y01 = yt0 + (yb0 - yt0) * v1;
        const y10 = yt1 + (yb1 - yt1) * v0;
        const y11 = yt1 + (yb1 - yt1) * v1;
        const p00 = ptW(x0, y00, zScoopTop(u0, y00));
        const p01 = ptW(x0, y01, zScoopTop(u0, y01));
        const p10 = ptW(x1, y10, zScoopTop(u1, y10));
        const p11 = ptW(x1, y11, zScoopTop(u1, y11));
        const n00 = scoopTopNorm(u0, y00);
        const n01 = scoopTopNorm(u0, y01);
        const n10 = scoopTopNorm(u1, y10);
        const n11 = scoopTopNorm(u1, y11);
        m.tri(p00, n00, p10, n10, p11, n11, hsCol, 2.0, 1.0);
        m.tri(p00, n00, p11, n11, p01, n01, hsCol, 2.0, 1.0);
      }

      const sB0 = u0 * u0 * (3.0 - 2.0 * u0);
      const sB1 = u1 * u1 * (3.0 - 2.0 * u1);
      const yMid0 = 0.5 * (yt0 + yb0), hw0 = 0.5 * (yb0 - yt0);
      const yMid1 = 0.5 * (yt1 + yb1), hw1 = 0.5 * (yb1 - yt1);
      const zBack0 = (a) => (-4.6 * (1.0 - sB0) + zPegBot * sB0) - Math.sin(a) * 18.0 * (1.0 - sB0);
      const zBack1 = (a) => (-4.6 * (1.0 - sB1) + zPegBot * sB1) - Math.sin(a) * 18.0 * (1.0 - sB1);
      const bkSegs = 8;
      for (let j = 0; j < bkSegs; j++) {
        const a0 = (j / bkSegs) * Math.PI;
        const a1 = ((j + 1) / bkSegs) * Math.PI;
        const mkBack = (x, yM, hw, zFn, sB, a) => {
          const y = yM + Math.cos(a) * hw;
          const z = zFn(a);
          const ny = Math.cos(a) * (1.0 - sB);
          const nz = -Math.max(0.25, Math.sin(a) * (1.0 - sB) + sB);
          return { p: ptW(x, y, z), n: v3Norm([0, ny, nz]) };
        };
        const q00 = mkBack(x0, yMid0, hw0, zBack0, sB0, a0);
        const q01 = mkBack(x0, yMid0, hw0, zBack0, sB0, a1);
        const q10 = mkBack(x1, yMid1, hw1, zBack1, sB1, a0);
        const q11 = mkBack(x1, yMid1, hw1, zBack1, sB1, a1);
        m.tri(q00.p, q00.n, q10.p, q10.n, q11.p, q11.n, hsSideCol, 2.0, 0.2);
        m.tri(q00.p, q00.n, q11.p, q11.n, q01.p, q01.n, hsSideCol, 2.0, 0.2);
      }

      const zBt0 = zBack0(Math.PI), zBt1 = zBack1(Math.PI);
      const zBb0 = zBack0(0), zBb1 = zBack1(0);
      const quadDir = (p1, p2, p3, p4, col, matId, matParam = 0) =>
        dirSign > 0
          ? m.quad(p1, p2, p3, p4, col, matId, matParam)
          : m.quad(p4, p3, p2, p1, col, matId, matParam);
      quadDir(ptW(x0, yt0, zBt0), ptW(x1, yt1, zBt1), ptW(x1, yt1, zScoopTop(u1, yt1)), ptW(x0, yt0, zScoopTop(u0, yt0)), hsSideCol, 2.0, 0.2);
      quadDir(ptW(x1, yb1, zBb1), ptW(x0, yb0, zBb0), ptW(x0, yb0, zScoopTop(u0, yb0)), ptW(x1, yb1, zScoopTop(u1, yb1)), hsSideCol, 2.0, 0.2);
    }

    // Flush dark walnut teardrop truss-rod plug (-4.2 .. -17.8 mm) + recessed hex bore
    {
      const plugCol = [0.14, 0.07, 0.04];
      const pNx = 10, pNy = 6;
      for (let i = 0; i < pNx; i++) {
        const t0 = i / pNx, t1 = (i + 1) / pNx;
        const x0 = -4.2 - t0 * 13.6;
        const x1 = -4.2 - t1 * 13.6;
        const u0 = (xScoopStart - x0) / scoopLen;
        const u1 = (xScoopStart - x1) / scoopLen;
        const hw0 = 2.75 * Math.sin(Math.pow(t0, 0.72) * Math.PI);
        const hw1 = 2.75 * Math.sin(Math.pow(t1, 0.72) * Math.PI);
        for (let j = 0; j < pNy; j++) {
          const v0 = -1 + (2 * j) / pNy;
          const v1 = -1 + (2 * (j + 1)) / pNy;
          const y00 = v0 * hw0, y01 = v1 * hw0;
          const y10 = v0 * hw1, y11 = v1 * hw1;
          const p00 = ptW(x0, y00, zScoopTop(u0, y00) + 0.12);
          const p01 = ptW(x0, y01, zScoopTop(u0, y01) + 0.12);
          const p10 = ptW(x1, y10, zScoopTop(u1, y10) + 0.12);
          const p11 = ptW(x1, y11, zScoopTop(u1, y11) + 0.12);
          const n00 = scoopTopNorm(u0, y00);
          const n01 = scoopTopNorm(u0, y01);
          const n10 = scoopTopNorm(u1, y10);
          const n11 = scoopTopNorm(u1, y11);
          m.tri(p00, n00, p10, n10, p11, n11, plugCol, 2.0, 0.0);
          m.tri(p00, n00, p11, n11, p01, n01, plugCol, 2.0, 0.0);
        }
      }
      const uBore = (xScoopStart - (-9.6)) / scoopLen;
      const pBore = ptW(-9.6, 0, zScoopTop(uBore, 0) + 0.18);
      m.ellipsoid(pBore, 1.65 * MM, 1.65 * MM, 0.35 * MM, 5, 10, [0.02, 0.02, 0.02], 6.0);
    }

    // 2. Original Boutique 6-in-Line Peghead Contour (-24.4 .. -174.5 mm), flipped to upright (+Y bass / -Y treble)
    const hsRaw = [[-24.4, -32.2], [-26.0, -32.7]];
    pushCubic2D(hsRaw, [-26.0, -32.7], [-30.5, -35.2], [-35.2, -35.3], [-39.0, -34.2], 6);
    const xRailEnd = -158.0;
    const yRailEnd = -34.2 + (-39.0 - xRailEnd) * Math.tan((16.6 * Math.PI) / 180);
    for (let i = 1; i <= 8; i++) {
      const f = i / 8;
      hsRaw.push([-39.0 + (xRailEnd - (-39.0)) * f, -34.2 + (yRailEnd - (-34.2)) * f]);
    }
    pushCubic2D(hsRaw, [xRailEnd, yRailEnd], [-168.5, 4.41], [-174.8, 10.8], [-174.2, 18.6], 9);
    pushCubic2D(hsRaw, [-174.2, 18.6], [-173.5, 27.2], [-164.5, 33.6], [-151.0, 33.4], 9);
    pushCubic2D(hsRaw, [-151.0, 33.4], [-139.0, 33.2], [-128.5, 27.8], [-114.0, 28.2], 7);
    pushCubic2D(hsRaw, [-114.0, 28.2], [-99.5, 28.6], [-86.0, 35.2], [-70.0, 35.4], 7);
    pushCubic2D(hsRaw, [-70.0, 35.4], [-53.0, 35.6], [-38.5, 29.4], [-26.0, 26.0], 8);
    hsRaw.push([-24.4, 25.6]);

    m.extrudeContourBeveled(
      flipYContour(hsRaw), ptW, dirSign,
      () => zPegTop,
      () => zPegBot,
      1.35,
      hsCol, hsSideCol, 2.0, 2.0, 1.0, 0.2
    );

    // 3. Multi-Angle Sealed Die-Cast Tuning Machines along TOP bass (+Y) rail
    const edgeAng = (16.6 * Math.PI) / 180;
    const caEdge = Math.cos(edgeAng), saEdge = Math.sin(edgeAng);
    const txEdge = -caEdge, tyEdge = -saEdge;
    const uxOut = -saEdge, uyOut = caEdge; // (-0.2857, +0.9583) perpendicular outward from +Y bass edge
    const twists = [-13, 17, -8, 20, -15, 11];

    this.tunerPostsMm = [];
    for (let s = 0; s < 6; s++) {
      const k = 5 - s; // 6E (s=5) -> k=0 (-39.5 mm), 1e (s=0) -> k=5 (-150.5 mm)
      const yStr = this.strYMm(s, 0);
      const px = -39.5 - k * 22.2;
      const py = yStr + 2.65; // -Y winding side aligns dead-straight with nut slot yStr
      const edgeDistMm = Math.max(9.5, (-39.0 - px) * uxOut + (34.2 - py) * uyOut);
      const postHeightMm = s >= 3 ? 9.2 : 8.0;
      const twistRad = (twists[s % twists.length] * Math.PI) / 180;

      this._buildTuningMachine3D(m, {
        originFn: (lx, ly, lz) => ptW(
          px + lx * txEdge + ly * uxOut,
          py + lx * tyEdge + ly * uyOut,
          zPegTop + lz
        ),
        nrmFn: (nx, ny, nz) => v3Norm([
          (nx * txEdge + ny * uxOut) * dirSign,
          nx * tyEdge + ny * uyOut,
          nz,
        ]),
        woodThickMm: 14.0,
        wormOffsetMm: 4.2,
        edgeDistMm,
        postHeightMm,
        isWound: s >= 3,
        isBass: false,
        twistRad,
        chromeCol,
      });

      this.tunerPostsMm[s] = [px, yStr, zPegTop + 4.45];
    }

    // 4. 1e / 2B Dual-Wing Butterfly String Tree (x = -76.0, y = -14.24 mm)
    {
      const xTree = -76.0;
      const yTree = 0.5 * (this.strYMm(0, 0) + this.strYMm(1, 0));
      m.cylinderZ(ptW(xTree, yTree, 0), 2.0 * MM, 2.0 * MM, -6.8 * MM, -3.3 * MM, 10, chromeCol, 1.0, 0.6);
      const tx0 = this.wxFromMm(xTree - 2.6), tx1 = this.wxFromMm(xTree + 2.6);
      m.box(
        Math.min(tx0, tx1), Math.max(tx0, tx1),
        -18.7 * MM, -9.8 * MM, -3.4 * MM, -2.2 * MM,
        chromeCol, 1.0, 0.6
      );
      m.ellipsoid(ptW(xTree, this.strYMm(1, 0), -2.8), 2.6 * MM, 1.6 * MM, 0.8 * MM, 5, 8, chromeCol, 1.0, 0.6);
      m.ellipsoid(ptW(xTree, this.strYMm(0, 0), -2.8), 2.6 * MM, 1.6 * MM, 0.8 * MM, 5, 8, chromeCol, 1.0, 0.6);
      m.ellipsoid(ptW(xTree, yTree, -2.0), 1.7 * MM, 1.7 * MM, 0.7 * MM, 5, 8, [0.58, 0.62, 0.68], 1.0, 0.6);
    }

    // 5. Upright Asymmetric Double-Cutaway Custom-24 Body (cutaway scoop cleared for 24F)
    const bodyCtrl = flipYContour([
      [398, -28.0],
      [414, -52.0],
      [392, -78.0],
      [350, -96.0],
      [327, -108.0],
      [338, -125.0],
      [376, -130.0],
      [432, -131.0],
      [512, -110.0],
      [592, -148.0],
      [662, -158.0],
      [718, -122.0],
      [742, -52.0],
      [746, 0.0],
      [742, 52.0],
      [718, 122.0],
      [662, 156.0],
      [590, 146.0],
      [514, 110.0],
      [452, 125.0],
      [402, 120.0],
      [382, 108.0],
      [396, 92.0],
      [444, 76.0],
      [476, 56.0],
      [468, 28.5],
      [412, 25.5],
    ]);
    const bodyPts = resampleClosedCatmull2D(bodyCtrl, 5);
    m.extrudeContourBeveled(
      bodyPts, ptW, dirSign,
      () => -5.4,
      () => -44.0,
      5.5,
      bodyCol, bodySideCol, 2.0, 2.0, 0.35, 0.1
    );

    // Chrome strap buttons (+Y upper horn, butt center)
    m.ellipsoid(ptW(322, 114, -22), 4.5 * MM, 4.5 * MM, 4.5 * MM, 6, 8, chromeCol, 1.0, 0.6);
    m.ellipsoid(ptW(753, 0, -24), 4.5 * MM, 4.5 * MM, 4.5 * MM, 6, 8, chromeCol, 1.0, 0.6);

    // 6. Iconic 3-Ply Pickguard (neck pocket notch shifted cleanly to 492.5 mm for 24F)
    const pgCtrl = flipYContour([
      [492.5, -28.8],
      [476, -62.0],
      [506, -64.0],
      [552, -56.0],
      [608, -70.0],
      [634, -46.0],
      [636, 46.0],
      [666, 94.0],
      [656, 134.0],
      [614, 138.0],
      [564, 120.0],
      [514, 94.0],
      [474, 105.0],
      [434, 103.0],
      [450, 82.0],
      [486, 56.0],
      [492.5, 28.5],
    ]);
    const pgPts = resampleClosedCatmull2D(pgCtrl, 5);
    m.extrudeContourBeveled(
      pgPts, ptW, dirSign,
      () => -3.5,
      () => -5.6,
      0.5,
      pgBlackCol, pgBlackCol, 2.0, 2.0
    );
    const pgInner = insetContour2D(pgPts, 1.8);
    m.extrudeContourBeveled(
      pgInner, ptW, dirSign,
      () => -3.0,
      () => -3.6,
      0.4,
      pgCol, pgCol, 2.0, 2.0, 0.25, 0.0
    );

    // 7. Three Single-Coil Pickups (spaced cleanly between 24F 491.5 mm and bridge 630 mm)
    const drawSingleCoil = (cxMm, tiltDeg) => {
      const tilt = (tiltDeg * Math.PI) / 180;
      const ca = Math.cos(tilt), sa = Math.sin(tilt);
      const makeRect = (hW, hL) => [
        [-hW, -hL], [hW, -hL], [hW, hL], [-hW, hL],
      ].map(([lx, ly]) => [cxMm + lx * ca - ly * sa, lx * sa + ly * ca]);
      m.extrudeContourBeveled(makeRect(9.8, 36.2), ptW, dirSign, () => -2.2, () => -3.2, 0.3, pickupBezelCol, pickupBezelCol, 2.0, 2.0);
      m.extrudeContourBeveled(makeRect(8.2, 34.4), ptW, dirSign, () => 1.0, () => -2.4, 1.1, pickupCol, [0.76, 0.75, 0.72], 2.0, 2.0);
      for (let s = 0; s < 6; s++) {
        const ly = this.strYMm(s, cxMm);
        const px = cxMm - ly * sa;
        const py = ly * ca;
        m.cylinderZ(ptW(px, py, 0), 2.5 * MM, 2.5 * MM, 0.8 * MM, 1.9 * MM, 10, poleCol, 1.0, 0.6);
      }
      [-39.5, 39.5].forEach((ly) => {
        const px = cxMm - ly * sa;
        const py = ly * ca;
        m.cylinderZ(ptW(px, py, 0), 1.8 * MM, 1.8 * MM, -3.0 * MM, -1.6 * MM, 8, [0.35, 0.37, 0.40], 1.0, 0.6);
      });
    };
    drawSingleCoil(512, 0);
    drawSingleCoil(558, 0);
    drawSingleCoil(605, 10);

    // 8. Chrome Synchronized Tremolo Bridge & 6 Saddles at exact 648.0 mm scale line
    const brX0 = this.wxFromMm(630), brX1 = this.wxFromMm(674);
    m.box(Math.min(brX0, brX1), Math.max(brX0, brX1), -38 * MM, 38 * MM, -5.6 * MM, -2.2 * MM, [0.56, 0.59, 0.63], 1.0, 0.6);
    for (let s = 0; s < 6; s++) {
      const sy = this.strYMm(s, SCALE_MM);
      const sx0 = this.wxFromMm(641), sx1 = this.wxFromMm(656);
      m.box(
        Math.min(sx0, sx1), Math.max(sx0, sx1),
        (sy - 3.6) * MM, (sy + 3.6) * MM,
        -2.3 * MM, 1.7 * MM,
        [0.34, 0.37, 0.42], 1.0, 0.6
      );
      m.ellipsoid(ptW(648.0, sy, 1.7), 1.8 * MM, 3.0 * MM, 0.8 * MM, 4, 8, chromeCol, 1.0, 0.6);
    }

    // 9. 3 Control Knobs + 5-way blade switch + Output jack plate on BOTTOM treble (-Y) side
    [
      [602, -54],
      [626, -86],
      [646, -116],
    ].forEach(([kx, ky]) => {
      m.cylinderZ(ptW(kx, ky, 0), 10.6 * MM, 10.2 * MM, -3.2 * MM, -1.6 * MM, 14, [0.52, 0.54, 0.57], 2.0);
      m.cylinderZ(ptW(kx, ky, 0), 9.4 * MM, 8.0 * MM, -1.6 * MM, 5.2 * MM, 14, pickupCol, 2.0);
    });
    const swX0 = this.wxFromMm(566), swX1 = this.wxFromMm(608);
    m.box(Math.min(swX0, swX1), Math.max(swX0, swX1), -95 * MM, -91 * MM, -3.2 * MM, -2.0 * MM, [0.10, 0.11, 0.13], 2.0);
    m.ellipsoid(ptW(586, -93, 3.2), 4.4 * MM, 2.8 * MM, 5.4 * MM, 6, 8, pickupCol, 2.0);
    m.ellipsoid(ptW(690, -108, -4.6), 18.0 * MM, 9.5 * MM, 2.2 * MM, 6, 12, chromeCol, 1.0, 0.6);
    m.ellipsoid(ptW(690, -108, -3.5), 5.2 * MM, 5.2 * MM, 1.5 * MM, 6, 10, [0.05, 0.05, 0.07], 6.0);
  }

  /**
   * Model B: Upright OM Venetian-Cutaway Acoustic Guitar (ported from Guitar Scale Tuner v2.7.1)
   * +Y (top)    = 6E bass side
   * -Y (bottom) = 1e treble side (Venetian cutaway & tortoiseshell teardrop pickguard)
   */
  _buildAcousticAssembly(m, ptW, dirSign, chromeCol, nutCol) {
    const spruceCol = [0.73, 0.50, 0.28];
    const sideCol = [0.27, 0.13, 0.07];
    const hsCol = [0.16, 0.10, 0.07];
    const bindCol = [0.92, 0.87, 0.76];
    const bridgeCol = [0.13, 0.08, 0.05];
    const guardCol = [0.26, 0.09, 0.04];

    // 1. Angled 11° 3+3 Acoustic Headstock
    const tiltRad = (11.0 * Math.PI) / 180;
    const ct = Math.cos(tiltRad), st = Math.sin(tiltRad);
    const hsWorld = (xMm, yMm, zLocalMm) => {
      const dx = xMm - (-3.4);
      const rx = -3.4 + dx * ct - zLocalMm * st;
      const rz = -0.5 + dx * st + zLocalMm * ct;
      return ptW(rx, yMm, rz);
    };

    const hsCtrl = flipYContour([
      [-3.4, -21.5],
      [-28, -28.0],
      [-65, -36.5],
      [-115, -36.5],
      [-148, -32.0],
      [-165, -18.0],
      [-168, 0.0],
      [-165, 18.0],
      [-148, 32.0],
      [-115, 36.5],
      [-65, 36.5],
      [-28, 28.0],
      [-3.4, 21.5],
    ]);
    const hsPts = resampleClosedCatmull2D(hsCtrl, 4);
    m.extrudeContourBeveled(
      hsPts, hsWorld, dirSign,
      () => -1.5,
      () => -16.0,
      1.2,
      hsCol, sideCol, 2.0, 2.0
    );

    // 3+3 Multi-Angle Sealed Die-Cast Chrome Tuning Machines (bass +Y, treble -Y)
    this.tunerPostsMm = [];
    const postXs = [-46, -82, -118];
    const getWorldPost = (px, py, zLoc) => {
      const dx = px - (-3.4);
      return [
        -3.4 + dx * ct - zLoc * st,
        py,
        -0.5 + dx * st + zLoc * ct,
      ];
    };
    const acTwists = [14, -10, 18];
    for (let i = 0; i < 3; i++) {
      const sBass = 5 - i;
      const px = postXs[i], pyB = 19.5;
      this._buildTuningMachine3D(m, {
        originFn: (lx, ly, lz) => hsWorld(px + lx, pyB + ly, -1.5 + lz),
        nrmFn: (nx, ny, nz) => v3Norm([
          (nx * ct - nz * st) * dirSign,
          ny,
          nx * st + nz * ct,
        ]),
        woodThickMm: 14.5,
        wormOffsetMm: -3.8,
        edgeDistMm: 15.5,
        postHeightMm: 9.0,
        isWound: true,
        isBass: false,
        twistRad: (acTwists[i] * Math.PI) / 180,
        chromeCol,
      });
      this.tunerPostsMm[sBass] = getWorldPost(px, pyB - 2.5, -1.5 + 4.45);

      const sTreb = i;
      const pyT = -19.5;
      this._buildTuningMachine3D(m, {
        originFn: (lx, ly, lz) => hsWorld(px + lx, pyT - ly, -1.5 + lz),
        nrmFn: (nx, ny, nz) => v3Norm([
          (nx * ct - nz * st) * dirSign,
          -ny,
          nx * st + nz * ct,
        ]),
        woodThickMm: 14.5,
        wormOffsetMm: -3.8,
        edgeDistMm: 15.5,
        postHeightMm: 8.2,
        isWound: false,
        isBass: false,
        twistRad: (-acTwists[i] * Math.PI) / 180,
        chromeCol,
      });
      this.tunerPostsMm[sTreb] = getWorldPost(px, pyT + 2.5, -1.5 + 4.45);
    }

    // 2. Smooth 24F OM Venetian-Cutaway Acoustic Body (cutaway on BOTTOM -Y 1e side!)
    const acCtrl = flipYContour([
      [359, -26.5],
      [366, -86.0],
      [398, -128.0],
      [448, -142.0],
      [512, -114.0],
      [586, -166.0],
      [668, -186.0],
      [758, -164.0],
      [818, -94.0],
      [834, 0.0],
      [818, 94.0],
      [758, 164.0],
      [668, 186.0],
      [586, 166.0],
      [512, 114.0],
      [458, 130.0],
      [426, 126.0],
      [412, 104.0],
      [442, 74.0],
      [464, 44.0],
      [420, 27.5],
    ]);
    const acPts = resampleClosedCatmull2D(acCtrl, 5);
    m.extrudeContourBeveled(
      acPts, ptW, dirSign,
      () => -5.2,
      () => -64.0,
      2.2,
      bindCol, sideCol, 2.0, 2.0
    );
    const spruceInner = insetContour2D(acPts, 3.0);
    m.extrudeContourBeveled(
      spruceInner, ptW, dirSign,
      () => -4.85,
      () => -5.8,
      0.0,
      spruceCol, spruceCol, 2.0, 2.0, 1.0, 0.0
    );

    // 3. Soundhole (center 528, 0, r=48 mm) + Concentric Inlaid Rosette Rings + Deep Cavity
    const shPos = ptW(528, 0, 0);
    m.ringOnPlane([shPos[0], shPos[1], -4.76 * MM], 49.0 * MM, 57.5 * MM, 0.30 * MM, 40, [0.85, 0.72, 0.48], 2.0);
    m.ringOnPlane([shPos[0], shPos[1], -4.73 * MM], 51.2 * MM, 53.0 * MM, 0.34 * MM, 40, [0.16, 0.08, 0.04], 2.0);
    m.ringOnPlane([shPos[0], shPos[1], -4.73 * MM], 54.4 * MM, 56.0 * MM, 0.34 * MM, 40, [0.16, 0.08, 0.04], 2.0);
    m.diskZ(shPos[0], shPos[1], -4.60 * MM, 48.0 * MM, 40, [0.02, 0.015, 0.015], 6.0);

    // 4. Tortoiseshell Teardrop Pickguard — strictly OUTSIDE rosette on BOTTOM treble (-Y) rim!
    const guardCtrl = flipYContour([
      [524, 59.5],
      [548, 56.0],
      [572, 42.0],
      [587, 35.0],
      [608, 56.0],
      [613, 88.0],
      [592, 114.0],
      [554, 112.0],
      [522, 92.0],
      [516, 72.0],
    ]);
    const guardPts = resampleClosedCatmull2D(guardCtrl, 4);
    m.extrudeContourBeveled(
      guardPts, ptW, dirSign,
      () => -4.25,
      () => -5.0,
      0.25,
      guardCol, guardCol, 2.0, 2.0, 0.3, 0.0
    );

    // 5. Ebony Belly Bridge + Compensated Bone Saddle (648 mm) + 6 Ivory Bridge Pins with dark dot centers
    const brCtrl = flipYContour([
      [636, -38.0],
      [636, 38.0],
      [646, 78.0],
      [666, 78.0],
      [675, 34.0],
      [675, -34.0],
      [666, -78.0],
      [646, -78.0],
    ]);
    const brPts = resampleClosedCatmull2D(brCtrl, 3);
    m.extrudeContourBeveled(
      brPts, ptW, dirSign,
      () => -0.8,
      () => -5.0,
      1.0,
      bridgeCol, bridgeCol, 2.0, 2.0
    );
    const sdX0 = this.wxFromMm(646.5), sdX1 = this.wxFromMm(649.8);
    m.box(
      Math.min(sdX0, sdX1), Math.max(sdX0, sdX1),
      -34.0 * MM, 34.0 * MM,
      -1.0 * MM, 2.2 * MM,
      nutCol, 2.0
    );
    for (let s = 0; s < 6; s++) {
      const py = this.strYMm(s, SCALE_MM);
      m.ellipsoid(ptW(662.0, py, -0.35), 2.5 * MM, 2.5 * MM, 1.9 * MM, 6, 8, nutCol, 2.0);
      m.ellipsoid(ptW(662.0, py, 1.45), 0.9 * MM, 0.9 * MM, 0.5 * MM, 4, 6, [0.10, 0.08, 0.06], 2.0);
    }
  }

  _solveHandAssignment(activeNotes, visionIsBarre = false) {
    const openNotes = [], fretted = [];
    activeNotes.forEach((n) => {
      if (!n || n.string < 1 || n.string > 6) return;
      if ((n.fret || 0) <= 0) openNotes.push(n);
      else fretted.push(n);
    });

    const activeByFinger = { 1: null, 2: null, 3: null, 4: null };
    let barreInfo = null;
    if (fretted.length >= 2) {
      const minF = Math.min(...fretted.map((n) => n.fret));
      const atMin = fretted.filter((n) => n.fret === minF);
      const hasExplicit = visionIsBarre || fretted.some((n) => n.is_barre && n.fret === minF);
      const f1Count = atMin.filter((n) => n.finger === 1).length;
      if (f1Count >= 2 || (hasExplicit && atMin.length >= 2)) {
        const sIdxs = atMin.map((n) => n.string - 1);
        barreInfo = {
          fret: minF,
          minS: Math.min(...sIdxs),
          maxS: Math.max(...sIdxs),
          finger: 1,
        };
        activeByFinger[1] = { s: barreInfo.maxS, fret: minF, finger: 1, note: atMin[0] };
      }
    }

    const remaining = [];
    fretted.forEach((n) => {
      const s = n.string - 1;
      if (barreInfo && n.fret === barreInfo.fret && s >= barreInfo.minS && s <= barreInfo.maxS) return;
      const f = n.finger >= 1 && n.finger <= 4 ? n.finger : 0;
      if (f && !activeByFinger[f]) activeByFinger[f] = { s, fret: n.fret, finger: f, note: n };
      else remaining.push({ s, fret: n.fret, finger: f, note: n });
    });
    remaining.sort((a, b) => a.fret - b.fret || b.s - a.s);
    remaining.forEach((item) => {
      const free = [1, 2, 3, 4].find((id) => !activeByFinger[id]);
      if (free) activeByFinger[free] = { ...item, finger: free };
    });

    return { openNotes, fretted, activeByFinger, barreInfo };
  }

  _buildDynamicMesh(activeNotes, tSec, isPlaying, visionIsBarre, visionFretWindow, visionFingerCurls = null) {
    const m = this.dynBuilder;
    const aura = this.auraBuilder;
    m.reset();
    aura.reset();
    const dirSign = this.leftHand ? 1 : -1;
    const isAcoustic = this.guitarType === "acoustic";
    const isMaple = this.wood === "maple";
    const effCapo = Math.max(0, Math.min(12, Number(this.capoFret) || 0));
    const physNotes = effCapo > 0
      ? activeNotes.map((n) => (n && n.fret > 0 ? { ...n, fret: Math.min(this.frets, n.fret + effCapo) } : n))
      : activeNotes;
    const { fretted, activeByFinger, barreInfo } = this._solveHandAssignment(physNotes, visionIsBarre);

    // Smooth hand anchor; hold steady during rests
    let targetAnchor = this.handAnchorFretSmoothed !== null ? this.handAnchorFretSmoothed : Math.max(1, effCapo + 1);
    if (fretted.length > 0) {
      targetAnchor = Math.max(1, Math.min(this.frets - 3, Math.min(...fretted.map((n) => n.fret))));
    } else if (visionFretWindow && visionFretWindow[0] >= 1) {
      targetAnchor = Math.max(1, Math.min(this.frets - 3, visionFretWindow[0] + effCapo));
    }
    if (this.handAnchorFretSmoothed === null || !isPlaying) {
      this.handAnchorFretSmoothed = targetAnchor;
    } else {
      this.handAnchorFretSmoothed += (targetAnchor - this.handAnchorFretSmoothed) * 0.24;
    }
    const anchorF = this.handAnchorFretSmoothed;
    const minDispF = Math.max(1, Math.round(anchorF));
    const maxDispF = Math.min(this.frets, minDispF + 3);

    const activeFretMask = new Float32Array(26);
    const contacts = new Float32Array(6 * 4);
    let cIdx = 0;

    const strNoteMap = new Map();
    physNotes.forEach((n) => {
      const prev = strNoteMap.get(n.string - 1);
      if (!prev || n.fret > prev.fret) strNoteMap.set(n.string - 1, n);
    });

    const ptW = (xMm, yMm, zMm) => this.mmToWorld(xMm, yMm, zMm);
    const zSaddleMm = isAcoustic ? 2.1 : 1.7;

    // 1. Unbroken End-to-End Physical Strings (Tuner Post -> String Tree -> Nut Slot -> Fret -> Saddle at 648 mm)
    for (let s = 0; s < 6; s++) {
      const activeN = strNoteMap.get(s) || null;
      const isWound = s >= 3;
      const baseR = (0.48 + s * 0.14) * MM;
      const baseCol = isMaple
        ? (isWound ? [0.46, 0.37, 0.29] : [0.50, 0.54, 0.60])
        : (isWound ? [0.76, 0.70, 0.60] : [0.88, 0.90, 0.93]);
      const actCol = activeN
        ? (isMaple
            ? [0.04, 0.34, 0.98]
            : (FINGER_COLORS_RGB[activeN.finger || 0] || [0.22, 0.74, 0.97]))
        : baseCol;
      const idleParam = isWound ? 0.3 : 0.0;
      const activeParam = isWound ? 1.3 : 1.0;

      const yNut = this.strYMm(s, 0);
      const ySaddle = this.strYMm(s, SCALE_MM);
      const zNut = this.archZMm(yNut) + 2.3;
      const pPostMm = this.tunerPostsMm[s] || [-40, yNut, -2];

      const span1Pts = [
        { p: ptW(pPostMm[0], pPostMm[1], pPostMm[2]), r: baseR * 0.92 },
      ];
      if (!isAcoustic && (s === 0 || s === 1)) {
        span1Pts.push({ p: ptW(-76.0, yNut, -3.2), r: baseR * 0.94 });
      }
      span1Pts.push({ p: ptW(-1.8, yNut, zNut + 0.1), r: baseR * 0.96 });
      span1Pts.push({ p: ptW(0, yNut, zNut), r: baseR });
      m.splineTube(span1Pts, 6, () => baseCol, 1.0, idleParam, 1.0, 1.0, false);

      if (activeN && activeN.fret > 0) {
        const f = Math.min(this.frets, activeN.fret);
        activeFretMask[f] = 1.0;
        const xPress = this.pressMm(f);
        const xWire = this.fretMm(f);
        const yPress = this.strYMm(s, xPress);
        const yWire = this.strYMm(s, xWire);
        const zPress = this.archZMm(yPress) + 1.1;
        const zWire = this.archZMm(yWire) + 1.1;

        m.splineTube(
          [
            { p: ptW(0, yNut, zNut), r: baseR },
            { p: ptW(xPress, yPress, zPress), r: baseR },
            { p: ptW(xWire, yWire, zWire), r: baseR },
          ],
          6, () => baseCol, 1.0, idleParam, 1.0, 1.0, false
        );

        const vibRings = [];
        const segs = 18;
        const vibRadius = baseR * (isMaple ? 1.26 : 1.15);
        for (let k = 0; k <= segs; k++) {
          const u = k / segs;
          const x = xWire + (SCALE_MM - xWire) * u;
          const y = yWire + (ySaddle - yWire) * u;
          const vib = Math.sin(u * Math.PI) * (isPlaying ? Math.sin(tSec * 52 + s * 1.9) * 1.6 : 0.45);
          const z = zWire + (zSaddleMm - zWire) * u + Math.abs(vib) * 0.25;
          vibRings.push({ p: ptW(x, y + vib * 0.55, z), r: vibRadius });
        }
        m.splineTube(vibRings, 6, () => actCol, 1.0, activeParam, 1.0, 1.0, false);

        const auraCol = isMaple ? [0.08, 0.38, 1.00] : actCol;
        const auraR = baseR * (isMaple ? 2.65 : 2.15);
        aura.splineTube(
          vibRings.map((rv) => ({ p: rv.p, r: auraR })),
          8, () => auraCol, 7.0, 0.0, 1.0, 1.0, false
        );

        if (cIdx < 6) {
          const cp = ptW(xPress, yPress, this.archZMm(yPress) + 0.4);
          contacts[cIdx * 4 + 0] = cp[0];
          contacts[cIdx * 4 + 1] = cp[1];
          contacts[cIdx * 4 + 2] = cp[2];
          contacts[cIdx * 4 + 3] = 1.0;
          cIdx++;
        }
      } else if (activeN && activeN.fret === 0) {
        const xStart = effCapo > 0 ? this.fretMm(effCapo) : 0;
        const yStart = this.strYMm(s, xStart);
        const zStart = this.archZMm(yStart) + (effCapo > 0 ? 1.1 : 2.3);
        if (effCapo > 0) {
          m.splineTube(
            [
              { p: ptW(0, yNut, zNut), r: baseR },
              { p: ptW(xStart, yStart, zStart), r: baseR },
            ],
            6, () => baseCol, 1.0, idleParam, 1.0, 1.0, false
          );
        }
        const vibRings = [];
        const segs = 20;
        const openActCol = isMaple ? [0.05, 0.40, 0.98] : [0.85, 0.94, 1.0];
        const vibRadius = baseR * (isMaple ? 1.26 : 1.15);
        for (let k = 0; k <= segs; k++) {
          const u = k / segs;
          const x = xStart + (SCALE_MM - xStart) * u;
          const y = yStart + (ySaddle - yStart) * u;
          const vib = Math.sin(u * Math.PI) * (isPlaying ? Math.sin(tSec * 46 + s) * 1.8 : 0.5);
          const z = zStart + (zSaddleMm - zStart) * u + Math.abs(vib) * 0.25;
          vibRings.push({ p: ptW(x, y + vib * 0.5, z), r: vibRadius });
        }
        m.splineTube(vibRings, 6, () => openActCol, 1.0, activeParam, 1.0, 1.0, false);

        const auraCol = isMaple ? [0.08, 0.38, 1.00] : openActCol;
        const auraR = baseR * (isMaple ? 2.65 : 2.15);
        aura.splineTube(
          vibRings.map((rv) => ({ p: rv.p, r: auraR })),
          8, () => auraCol, 7.0, 0.0, 1.0, 1.0, false
        );
        const openRingCol = isMaple ? [0.06, 0.38, 0.98] : [0.92, 0.95, 1.0];
        m.ringOnPlane(ptW(xStart, yStart, zStart + 0.5), 2.8 * MM, 4.2 * MM, 0.9 * MM, 16, openRingCol, 5.0);
      } else {
        m.splineTube(
          [
            { p: ptW(0, yNut, zNut), r: baseR },
            { p: ptW(SCALE_MM, ySaddle, zSaddleMm), r: baseR },
          ],
          6, () => baseCol, 1.0, idleParam, 1.0, 1.0, false
        );
      }
    }

    // 2. Plan 4 Fingers in Upright Anatomical Hand Scale (ZERO bone stretching!)
    const fingerPlans = {};
    const sameFretGroups = {};
    for (let fIdx = 1; fIdx <= 4; fIdx++) {
      const act = activeByFinger[fIdx];
      const isBarreF1 = fIdx === 1 && Boolean(barreInfo);
      if (isBarreF1) {
        fingerPlans[fIdx] = { id: fIdx, isActive: true, isBarreF1: true, tipF: barreInfo.fret, tipS: barreInfo.maxS };
      } else if (act && act.fret > 0) {
        if (!sameFretGroups[act.fret]) sameFretGroups[act.fret] = [];
        sameFretGroups[act.fret].push({ id: fIdx, target: act });
      } else {
        fingerPlans[fIdx] = { id: fIdx, isActive: false, isBarreF1: false };
      }
    }
    Object.keys(sameFretGroups).forEach((fKey) => {
      const grp = sameFretGroups[fKey].sort((a, b) => a.id - b.id);
      const fVal = Number(fKey);
      grp.forEach((item, idx) => {
        const pos = grp.length >= 2 ? idx - (grp.length - 1) * 0.5 : 0;
        const spread = grp.length >= 3 ? 0.14 : 0.10;
        fingerPlans[item.id] = {
          id: item.id,
          isActive: true,
          isBarreF1: false,
          tipF: Math.max(0.55, Math.min(this.frets, fVal + pos * spread)),
          tipS: item.target.s,
        };
      });
    });

    const activeList = [1, 2, 3, 4].filter((id) => fingerPlans[id].isActive).map((id) => fingerPlans[id]);
    const meanActiveS = activeList.length > 0 ? activeList.reduce((acc, p) => acc + p.tipS, 0) / activeList.length : 2.2;
    const maxActiveS = activeList.length > 0 ? Math.max(...activeList.map((p) => p.tipS)) : 2.0;
    const hoverS = Math.max(1.2, Math.min(3.5, meanActiveS * 0.55 + 0.85));

    // Monotonic hover target frets (never cross fingers!)
    for (let fIdx = 1; fIdx <= 4; fIdx++) {
      const plan = fingerPlans[fIdx];
      if (plan.isActive) continue;
      const lo = activeList.filter((a) => a.id < fIdx).pop() || null;
      const hi = activeList.find((a) => a.id > fIdx) || null;
      if (lo && hi) plan.tipF = lo.tipF + (hi.tipF - lo.tipF) * ((fIdx - lo.id) / (hi.id - lo.id));
      else if (lo) plan.tipF = Math.min(this.frets, lo.tipF + (fIdx - lo.id) * 0.72);
      else if (hi) plan.tipF = Math.max(0.65, hi.tipF - (hi.id - fIdx) * 0.72);
      else plan.tipF = Math.min(this.frets, anchorF + (fIdx - 1) * 0.72);
      plan.tipS = hoverS;
    }
    // Enforce monotonic ordering x(1) <= x(2) <= x(3) <= x(4) on hover fingers
    for (let fIdx = 2; fIdx <= 4; fIdx++) {
      if (!fingerPlans[fIdx].isActive && fingerPlans[fIdx].tipF < fingerPlans[fIdx - 1].tipF + 0.15) {
        fingerPlans[fIdx].tipF = Math.min(this.frets, fingerPlans[fIdx - 1].tipF + 0.15);
      }
    }

    const anchorInt = Math.max(1, Math.min(this.frets - 1, Math.round(anchorF)));
    const localSpanMm = Math.max(14.0, this.fretMm(anchorInt) - this.fretMm(anchorInt - 1));
    const rScale = Math.max(0.88, Math.min(1.06, localSpanMm / 31.0));

    // True Adult Human Phalanx Lengths (STRICTLY NO STRETCHING!)
    const L_midRef = 85.0 * rScale * MM;
    const digitLenScale = [0, 0.92, 1.00, 0.95, 0.80];
    const mcpRadii = [0, 7.6 * MM, 8.1 * MM, 7.5 * MM, 6.4 * MM];
    const hoverYOffsetMm = [0, -2.5, 2.0, 0.5, -4.5];

    const tipMinF = Math.min(fingerPlans[1].tipF, fingerPlans[2].tipF, fingerPlans[3].tipF, fingerPlans[4].tipF);
    const tipMaxF = Math.max(fingerPlans[1].tipF, fingerPlans[2].tipF, fingerPlans[3].tipF, fingerPlans[4].tipF);
    const mcpCenterF = Math.max(0.55, Math.min(this.frets - 0.5, (tipMinF + tipMaxF) * 0.5 + 0.02));
    const fcCenter = this.fretCoordMm(0, mcpCenterF);
    const reachRatio = barreInfo ? 0.65 : Math.max(0, Math.min(1, meanActiveS / 5));

    const fcSpan1 = this.fretCoordMm(0, fingerPlans[1].tipF);
    const fcSpan4 = this.fretCoordMm(0, fingerPlans[4].tipF);
    const mcpStepMm = Math.max(16.5 * rScale, Math.min(20.5 * rScale, Math.abs(fcSpan4.xMm - fcSpan1.xMm) / 2.9));
    const mcpIndexOffset = [0, -1.46, -0.48, 0.48, 1.44];
    const mcpYArchMm = [0, 4.5, 7.0, 5.2, 1.8];

    // Place MCP knuckles BELOW the -Y (1e treble) neck edge & under the fretboard plane (z < 0)!
    const mcpMm = {};
    for (let fIdx = 1; fIdx <= 4; fIdx++) {
      const plan = fingerPlans[fIdx];
      const fcTip = this.fretCoordMm(plan.tipS, plan.tipF);
      const nomX = fcCenter.xMm + mcpIndexOffset[fIdx] * mcpStepMm;
      const mcpX = plan.isBarreF1 ? this.pressMm(barreInfo.fret) - 1.5 : nomX + 0.22 * (fcTip.xMm - nomX);
      const hwHere = this.halfNeckMm(mcpX);
      const mcpY = -hwHere - (7.0 - 9.5 * reachRatio) * rScale - mcpYArchMm[fIdx] * 0.65 * rScale;
      const mcpZ = (-13.0 - 5.5 * reachRatio) * (plan.isBarreF1 ? 0.90 : 1.0);
      mcpMm[fIdx] = [mcpX, mcpY, mcpZ];
    }

    // Build Fingertip Targets (in mm first so palm shift can guarantee ZERO bone stretching)
    const tipMm = {};
    for (let fIdx = 1; fIdx <= 4; fIdx++) {
      const plan = fingerPlans[fIdx];
      const rTip = mcpRadii[fIdx] * rScale * (plan.isBarreF1 ? 0.84 : 0.78) / MM;
      const fcTip = this.fretCoordMm(plan.tipS, plan.tipF);
      if (plan.isActive) {
        const txMm = plan.isBarreF1 ? this.pressMm(barreInfo.fret) : fcTip.xMm;
        const tyMm = fcTip.yMm;
        tipMm[fIdx] = [txMm, tyMm, this.archZMm(tyMm) + 1.1 + rTip * (plan.isBarreF1 ? 0.72 : 0.66)];
      } else {
        const curlHint = Array.isArray(visionFingerCurls) ? Math.max(0, Math.min(1, visionFingerCurls[fIdx - 1] || 0.4)) : 0.45;
        const yRef = this.strYMm(Math.min(5, Math.round(hoverS)), fcTip.xMm) + hoverYOffsetMm[fIdx] * rScale;
        const hoverZ = this.archZMm(yRef) + 8.5 + (1.0 - curlHint) * 9.0 + (fIdx - 1) * 0.7;
        tipMm[fIdx] = [fcTip.xMm, yRef, hoverZ];
      }
    }

    // Adaptive Palm Shift: pull MCP/palm closer whenever any active fingertip exceeds 92% max reach (no stretching!)
    for (let iter = 0; iter < 4; iter++) {
      let shiftX = 0, shiftY = 0, shiftZ = 0, count = 0;
      for (let fIdx = 1; fIdx <= 4; fIdx++) {
        if (!fingerPlans[fIdx].isActive) continue;
        const maxReachMm = (L_midRef * digitLenScale[fIdx] / MM) * 0.92;
        const dx = tipMm[fIdx][0] - mcpMm[fIdx][0];
        const dy = tipMm[fIdx][1] - mcpMm[fIdx][1];
        const dz = tipMm[fIdx][2] - mcpMm[fIdx][2];
        const dist = Math.hypot(dx, dy, dz) || 1;
        if (dist > maxReachMm) {
          const pull = dist - maxReachMm;
          shiftX += (dx / dist) * pull;
          shiftY += (dy / dist) * pull;
          shiftZ += (dz / dist) * pull;
          count++;
        }
      }
      if (count === 0) break;
      const sx = shiftX / count, sy = shiftY / count, sz = shiftZ / count;
      for (let fIdx = 1; fIdx <= 4; fIdx++) {
        mcpMm[fIdx][0] += sx;
        mcpMm[fIdx][1] += sy;
        mcpMm[fIdx][2] = Math.min(-3.0, mcpMm[fIdx][2] + sz);
      }
    }

    const mcpNodes = {};
    for (let fIdx = 1; fIdx <= 4; fIdx++) {
      mcpNodes[fIdx] = ptW(mcpMm[fIdx][0], mcpMm[fIdx][1], mcpMm[fIdx][2]);
    }

    // Realistic Opaque Skin Colors
    const skinBase = [0.89, 0.70, 0.57];
    const nailCol = [0.95, 0.86, 0.82];
    const fingerSkinCol = (tint) => [skinBase[0] * tint, skinBase[1] * tint, skinBase[2] * tint];
    const fanX = [0, -0.09, -0.02, 0.04, 0.11];

    // Constrained Non-Stretching Anatomical IK with Fretboard Collision Guard
    const solveAnatomicalIK = (fIdx, mcpMmP, tipMmP, L1mm, L2mm, L3mm, radMm, isBarreFlat = false) => {
      const mcp = ptW(mcpMmP[0], mcpMmP[1], mcpMmP[2]);
      const tip = ptW(tipMmP[0], tipMmP[1], tipMmP[2]);
      const v = v3Sub(tip, mcp);
      const dRaw = Math.hypot(v[0], v[1], v[2]) || 1;
      const L1 = L1mm * MM, L2 = L2mm * MM, L3 = L3mm * MM;
      const Lsum = L1 + L2 + L3;
      const d = Math.max(8, Math.min(Lsum * 0.96, dRaw));
      const e = [v[0] / dRaw, v[1] / dRaw, v[2] / dRaw];

      // Arch curls up & over the -Y treble edge toward +Z
      const ux0 = dirSign * fanX[fIdx];
      const uy0 = isBarreFlat ? -0.10 : -0.22;
      const uz0 = 1.0;
      const uDot = ux0 * e[0] + uy0 * e[1] + uz0 * e[2];
      let u = [ux0 - uDot * e[0], uy0 - uDot * e[1], uz0 - uDot * e[2]];
      if (Math.hypot(u[0], u[1], u[2]) < 1e-4) u = [0, 0, 1];
      u = v3Norm(u);

      const dipRatio = isBarreFlat ? 0.25 : 0.66;
      const evalChain = (pipRad) => {
        const phi = Math.min(1.25, Math.max(0.14, dipRatio * pipRad));
        const rx = L1 + L2 * Math.cos(pipRad) + L3 * Math.cos(pipRad + phi);
        const ry = -(L2 * Math.sin(pipRad) + L3 * Math.sin(pipRad + phi));
        return { rx, ry, dist: Math.hypot(rx, ry) };
      };
      let lo = isBarreFlat ? 0.04 : 0.22;
      let hi = isBarreFlat ? 0.26 : 1.75;
      for (let it = 0; it < 14; it++) {
        const mid = (lo + hi) * 0.5;
        if (evalChain(mid).dist > d) lo = mid;
        else hi = mid;
      }
      const pipRad = (lo + hi) * 0.5;
      const solved = evalChain(pipRad);
      const alpha = -Math.atan2(solved.ry, solved.rx);
      const p1x = L1 * Math.cos(alpha), p1y = L1 * Math.sin(alpha);
      const p2x = p1x + L2 * Math.cos(alpha - pipRad), p2y = p1y + L2 * Math.sin(alpha - pipRad);

      const pipW = [mcp[0] + p1x * e[0] + p1y * u[0], mcp[1] + p1x * e[1] + p1y * u[1], mcp[2] + p1x * e[2] + p1y * u[2]];
      const dipW = [mcp[0] + p2x * e[0] + p2y * u[0], mcp[1] + p2x * e[1] + p2y * u[1], mcp[2] + p2x * e[2] + p2y * u[2]];

      // Fretboard surface collision guard: elevate PIP/DIP above fretboard when passing over strings
      const guardJoint = (jw) => {
        const xMm = ORIGIN_MM + jw[0] / (dirSign * MM);
        const yMm = jw[1] / MM;
        const hw = this.halfNeckMm(xMm);
        if (Math.abs(yMm) < hw + 2.5) {
          const minZ = (this.archZMm(yMm) + radMm + 1.8) * MM;
          if (jw[2] < minZ) jw[2] = minZ;
        }
        return jw;
      };
      return { mcp, pip: guardJoint(pipW), dip: guardJoint(dipW), tip };
    };

    const badgeAnchors = [];
    // Tensioned spline (straighter real phalanx shafts with rounded knuckles)
    const tensionSpline = (p0, p1, p2, p3, t, tension = 0.30) => {
      const t2 = t * t, t3 = t2 * t;
      const m1 = (i) => tension * (p2[i] - p0[i]);
      const m2 = (i) => tension * (p3[i] - p1[i]);
      return [0, 1, 2].map(
        (i) =>
          (2 * t3 - 3 * t2 + 1) * p1[i] +
          (t3 - 2 * t2 + t) * m1(i) +
          (-2 * t3 + 3 * t2) * p2[i] +
          (t3 - t2) * m2(i)
      );
    };

    for (let fIdx = 1; fIdx <= 4; fIdx++) {
      const plan = fingerPlans[fIdx];
      const totalLmm = (L_midRef / MM) * digitLenScale[fIdx];
      const L1mm = totalLmm * 0.494, L2mm = totalLmm * 0.300, L3mm = totalLmm * 0.206;
      const rM = mcpRadii[fIdx] * rScale;
      const rTip = rM * (plan.isBarreF1 ? 0.84 : 0.78);
      const fcTip = this.fretCoordMm(plan.tipS, plan.tipF);

      const ik = solveAnatomicalIK(fIdx, mcpMm[fIdx], tipMm[fIdx], L1mm, L2mm, L3mm, (rTip / MM) * 0.85, plan.isBarreF1);
      const ctrl = [ik.mcp, ik.pip, ik.dip, ik.tip];

      const rings = [];
      const segsPerSpan = 6;
      for (let sp = 0; sp < 3; sp++) {
        const p0 = ctrl[Math.max(0, sp - 1)], p1 = ctrl[sp], p2 = ctrl[sp + 1], p3 = ctrl[Math.min(3, sp + 2)];
        for (let k = 0; k < segsPerSpan; k++) {
          const lt = k / segsPerSpan;
          const u = (sp + lt) / 3;
          const pos = tensionSpline(p0, p1, p2, p3, lt, 0.30);
          let rad = rM * (1.0 - 0.22 * u);
          if (Math.abs(u - 0.48) < 0.05) rad *= 1.03;
          if (Math.abs(u - 0.78) < 0.04) rad *= 1.02;
          const tint = Math.abs(u - 0.48) < 0.04 || Math.abs(u - 0.78) < 0.04 ? 0.92 : 0.98 + 0.04 * (1 - u);
          rings.push({
            p: pos,
            r: rad,
            rxScale: plan.isBarreF1 ? 1.12 : 1.05,
            rzScale: plan.isBarreF1 ? 0.80 : 0.92,
            tint,
          });
        }
      }
      rings.push({ p: ik.tip, r: rTip, rxScale: plan.isBarreF1 ? 1.08 : 1.04, rzScale: 0.88, tint: 0.99 });

      m.splineTube(rings, 14, (_u, tint) => fingerSkinCol(tint), 3.0, 0.0, 1.0, 1.0, true);

      // 3D Color-coded Finger ID Band
      const bandCol = FINGER_COLORS_RGB[fIdx];
      m.splineTube(
        [
          { p: rings[3].p, r: rings[3].r + 0.55, rxScale: 1.07, rzScale: 0.93 },
          { p: rings[5].p, r: rings[5].r + 0.55, rxScale: 1.07, rzScale: 0.93 },
        ],
        14, () => bandCol, 5.0, 0.0, 1.0, 1.0, false
      );

      // 3D Glossy Fingernail
      const nPos = [
        ik.dip[0] * 0.35 + ik.tip[0] * 0.65,
        ik.dip[1] * 0.35 + ik.tip[1] * 0.65,
        ik.dip[2] * 0.35 + ik.tip[2] * 0.65 + rTip * 0.70,
      ];
      m.ellipsoid(nPos, rTip * 0.56, rTip * 0.64, rTip * 0.24, 6, 10, nailCol, 4.0);

      // Crisp 3D Contact Halo Ring flat on fretboard
      const ringCol = (isMaple && fIdx === 3) ? [0.92, 0.36, 0.04] : bandCol;
      if (plan.isActive) {
        if (plan.isBarreF1) {
          for (let s = barreInfo.minS; s <= barreInfo.maxS; s++) {
            const nHere = physNotes.find((n) => n.string - 1 === s && n.fret === barreInfo.fret);
            if (!nHere) continue;
            const bx = this.pressMm(barreInfo.fret);
            const by = this.strYMm(s, bx);
            m.ringOnPlane(ptW(bx, by, this.archZMm(by) + 0.35), 4.8 * MM, 7.0 * MM, 0.9 * MM, 18, ringCol, 5.0);
          }
        } else {
          m.ringOnPlane(ptW(fcTip.xMm, fcTip.yMm, this.archZMm(fcTip.yMm) + 0.35), 5.0 * MM, 7.4 * MM, 0.9 * MM, 20, ringCol, 5.0);
        }
      }

      badgeAnchors.push({
        id: fIdx,
        isActive: plan.isActive,
        pos: [ik.pip[0], ik.pip[1] - 2 * MM, ik.pip[2] + 15 * MM],
      });
    }

    // 3. Seamless Unified Lofted Palm-to-Wrist Mesh (no separate metacarpal ribs!)
    const avgMcpX = (mcpMm[1][0] + mcpMm[2][0] + mcpMm[3][0] + mcpMm[4][0]) * 0.25;
    const avgMcpY = (mcpMm[1][1] + mcpMm[2][1] + mcpMm[3][1] + mcpMm[4][1]) * 0.25;
    const avgMcpZ = (mcpMm[1][2] + mcpMm[2][2] + mcpMm[3][2] + mcpMm[4][2]) * 0.25;
    const wristMm = [avgMcpX + 3.0 * rScale, avgMcpY - 17.5 * rScale, avgMcpZ - 18.0 * rScale];
    const knuckleCenterMm = [0.5 * (mcpMm[1][0] + mcpMm[4][0]), avgMcpY + 1.0 * rScale, avgMcpZ + 0.5];
    const knuckleHalfX = 0.5 * Math.abs(mcpMm[4][0] - mcpMm[1][0]) + 7.2 * rScale;

    {
      const nRings = 7;
      const nSegs = 20;
      const rings = [];
      for (let ri = 0; ri < nRings; ri++) {
        const t = ri / (nRings - 1);
        const s = t * t * (3 - 2 * t); // smoothstep taper from wrist to knuckle arch
        const cx = wristMm[0] + (knuckleCenterMm[0] - wristMm[0]) * t;
        const cy = wristMm[1] + (knuckleCenterMm[1] - wristMm[1]) * t;
        const cz = wristMm[2] + (knuckleCenterMm[2] - wristMm[2]) * t;
        const rx = (16.5 + (knuckleHalfX / rScale - 16.5) * Math.pow(t, 0.72)) * rScale;
        const rz = (9.5 + (7.6 - 9.5) * s) * rScale;
        const col = fingerSkinCol(0.91 + 0.06 * t);
        const ring = [];
        for (let si = 0; si < nSegs; si++) {
          const th = (si / nSegs) * Math.PI * 2;
          const ct = Math.cos(th), st = Math.sin(th);
          const dorsalArch = st > 0 ? Math.cos(ct * Math.PI * 0.5) * 2.2 * rScale * t : 0;
          const px = cx + ct * rx;
          const py = cy + st * 2.2 * rScale;
          const pz = cz + st * rz + dorsalArch;
          const nrm = v3Norm([dirSign * ct * (rz / Math.max(1, rx)), 0.12 * (1 - t), st]);
          ring.push({ p: ptW(px, py, pz), n: nrm, c: col });
        }
        rings.push(ring);
      }

      for (let ri = 0; ri < nRings - 1; ri++) {
        const r0 = rings[ri], r1 = rings[ri + 1];
        for (let si = 0; si < nSegs; si++) {
          const sn = (si + 1) % nSegs;
          m.tri(r0[si].p, r0[si].n, r1[si].p, r1[si].n, r1[sn].p, r1[sn].n, r0[si].c, 3.0);
          m.tri(r0[si].p, r0[si].n, r1[sn].p, r1[sn].n, r0[sn].p, r0[sn].n, r0[si].c, 3.0);
        }
      }
      // Wrist & knuckle end caps
      const wCapC = ptW(wristMm[0], wristMm[1], wristMm[2]);
      const wCapN = v3Norm([0, -1, -0.3]);
      for (let si = 0; si < nSegs; si++) {
        const sn = (si + 1) % nSegs;
        m.tri(wCapC, wCapN, rings[0][sn].p, wCapN, rings[0][si].p, wCapN, fingerSkinCol(0.89), 3.0);
      }
      const kCapC = ptW(knuckleCenterMm[0], knuckleCenterMm[1], knuckleCenterMm[2]);
      const kCapN = v3Norm([0, 1, 0.25]);
      for (let si = 0; si < nSegs; si++) {
        const sn = (si + 1) % nSegs;
        m.tri(kCapC, kCapN, rings[nRings - 1][si].p, kCapN, rings[nRings - 1][sn].p, kCapN, fingerSkinCol(0.96), 3.0);
      }
      // Smooth knuckle ridge blending into finger roots
      const m1 = mcpNodes[1], m2 = mcpNodes[2], m3 = mcpNodes[3], m4 = mcpNodes[4];
      m.splineTube(
        [
          { p: m1, r: 8.8 * rScale * MM, rxScale: 1.0, rzScale: 0.78, tint: 0.96 },
          { p: m2, r: 9.4 * rScale * MM, rxScale: 1.0, rzScale: 0.80, tint: 0.99 },
          { p: m3, r: 9.0 * rScale * MM, rxScale: 1.0, rzScale: 0.78, tint: 0.98 },
          { p: m4, r: 8.0 * rScale * MM, rxScale: 1.0, rzScale: 0.74, tint: 0.94 },
        ],
        12, (_u, tint) => fingerSkinCol(tint), 3.0, 0.0, 1.0, 1.0, true
      );
    }

    // 4. Collision-Free Rear Thumb (CMC -> MCP -> IP -> Tip)
    // ALWAYS stays strictly outside the fretboard wood (behind C-back or outside +hwTh top bass binding)
    const thBaseF = Math.max(0.4, mcpCenterF - 0.55);
    const fcTh = this.fretCoordMm(5, thBaseF);
    const hwTh = this.halfNeckMm(fcTh.xMm);
    const useRearPad = Boolean(barreInfo) || maxActiveS >= 4;
    const thStartMm = [wristMm[0] - 12 * rScale, -hwTh * 0.65 - 10 * rScale, -28.0 * rScale];
    const thumbRings = useRearPad
      ? [
          { p: ptW(thStartMm[0], thStartMm[1], thStartMm[2]), r: 9.5 * rScale * MM, tint: 0.90 },
          { p: ptW(avgMcpX - 4 * rScale, -4.0, -31.0), r: 8.2 * rScale * MM, tint: 0.93 },
          { p: ptW(avgMcpX + 3 * rScale, 6.0, -24.5), r: 7.4 * rScale * MM, tint: 0.96 },
          { p: ptW(avgMcpX + 8 * rScale, 12.0, -20.5), r: 6.4 * rScale * MM, tint: 0.98 },
        ]
      : [
          { p: ptW(thStartMm[0], thStartMm[1], thStartMm[2]), r: 9.5 * rScale * MM, tint: 0.90 },
          { p: ptW(avgMcpX - 6 * rScale, hwTh * 0.25, -27.5), r: 8.4 * rScale * MM, tint: 0.94 },
          { p: ptW(avgMcpX - 1 * rScale, hwTh + 6.5, -14.5), r: 7.6 * rScale * MM, tint: 0.97 },
          { p: ptW(avgMcpX + 5 * rScale, hwTh + 7.2, -2.5), r: 6.6 * rScale * MM, tint: 1.00 },
        ];
    m.splineTube(thumbRings, 12, (_u, tint) => fingerSkinCol(tint), 3.0, 0.0, 1.08, 0.88, true);

    const gl = this.gl;
    const verts = m.toFloat32();
    this._dynVertCount = verts.length / 11;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.dynBuf.vbo);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.DYNAMIC_DRAW);

    const auraVerts = aura.toFloat32();
    this._auraVertCount = auraVerts.length / 11;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.auraBuf.vbo);
    gl.bufferData(gl.ARRAY_BUFFER, auraVerts, gl.DYNAMIC_DRAW);

    return {
      minDispF,
      maxDispF,
      barreInfo,
      activeFretMask,
      contacts,
      badgeAnchors,
      thumbPos: thumbRings[3].p,
      thumbRearPad: useRearPad,
      anchorF,
    };
  }

  render(data) {
    this.lastData = data;
    const rect = this.glCanvas.getBoundingClientRect();
    if (rect.width < 8 || rect.height < 8) {
      return { minDispF: 1, maxDispF: 4, barreInfo: null };
    }

    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const pw = Math.floor(rect.width * dpr);
    const ph = Math.floor(rect.height * dpr);
    if (this.glCanvas.width !== pw || this.glCanvas.height !== ph) {
      this.glCanvas.width = pw;
      this.glCanvas.height = ph;
    }
    if (this.hudCanvas.width !== pw || this.hudCanvas.height !== ph) {
      this.hudCanvas.width = pw;
      this.hudCanvas.height = ph;
    }
    this.hudCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

    if (!this.ready) {
      return { minDispF: 1, maxDispF: 4, barreInfo: null };
    }

    const {
      activeNotes = [],
      tuningMidi = [64, 59, 55, 50, 45, 40],
      guitarType = null,
      capoFret = undefined,
      tSec = 0,
      isPlaying = false,
      visionIsBarre = false,
      visionFretWindow = null,
      visionFingerCurls = null,
    } = data;

    if (guitarType && guitarType !== this.guitarType) {
      this.guitarType = guitarType === "acoustic" ? "acoustic" : "electric";
      this._staticKey = "";
    }
    if (capoFret !== undefined) {
      const nextCapo = Math.max(0, Math.min(12, Number(capoFret) || 0));
      if (nextCapo !== this.capoFret) {
        this.capoFret = nextCapo;
        this._staticKey = "";
      }
    }

    this._rebuildStaticGuitarMesh();
    const info = this._buildDynamicMesh(activeNotes, tSec, isPlaying, visionIsBarre, visionFretWindow, visionFingerCurls);

    const aspect = rect.width / rect.height;
    const is2D = Math.abs(this.tiltDeg) < 1.5 && Math.abs(this.yawDeg) < 1.5;
    const fovRad = ((is2D ? 15 : 32) * Math.PI) / 180;
    // Frame entire guitar (headstock tip -> body butt) comfortably inside the viewport
    const fitHalfW = this.guitarType === "acoustic" ? 810 : 755;
    const autoDist = fitHalfW / Math.max(0.35, Math.tan(fovRad * 0.5) * Math.max(1.15, aspect));
    const camDist = (this.compact ? (is2D ? 2650 : 1320) : Math.max(is2D ? 3600 : 1620, autoDist * (is2D ? 1.15 : 1.07))) / this.zoom;
    const tiltRad = (this.tiltDeg * Math.PI) / 180;
    const yawRad = (this.yawDeg * Math.PI) / 180;
    const focusWx = this.compact
      ? this.wxFromMm(this.fretMm(Math.min(this.frets - 1, info.anchorF + 1.4))) * 0.85
      : this.wxFromMm(this.guitarType === "acoustic" ? 330 : 284);

    const P = m4Perspective(fovRad, aspect, 80, 6800);
    let V = m4Translate(this.panX * 0.72, -this.panY * 0.72, -camDist);
    V = m4Mul(V, m4RotX(-tiltRad));
    V = m4Mul(V, m4RotZ(yawRad));
    V = m4Mul(V, m4Translate(-focusWx, 0, 0));
    const VP = m4Mul(P, V);

    const camPos = [
      focusWx + Math.sin(-yawRad) * Math.sin(tiltRad) * camDist,
      -Math.cos(yawRad) * Math.sin(tiltRad) * camDist,
      Math.cos(tiltRad) * camDist,
    ];

    // Fixed centered overhead-front studio key light (azimuth 0°)
    const keyDir = v3Norm([0.0, -0.34, 0.94]);
    const lightTarget = [0, 0, 0];
    const lightEye = v3Add(lightTarget, [keyDir[0] * 1000, keyDir[1] * 1000, keyDir[2] * 1000]);
    const Vlight = m4LookAt(lightEye, lightTarget, [0, 1, 0]);
    const Plight = m4Ortho(-880, 920, -380, 380, 120, 2100);
    const lightVP = m4Mul(Plight, Vlight);

    const gl = this.gl;
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);

    // PASS 1: 2048x2048 Real Depth Shadow Map
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
    gl.viewport(0, 0, this.shadowSize, this.shadowSize);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.useProgram(this.shadowProg);
    gl.uniformMatrix4fv(this.uShadow.uLightVP, false, lightVP);

    gl.bindVertexArray(this.staticBuf.vao);
    gl.drawArrays(gl.TRIANGLES, 0, this._staticVertCount);
    gl.bindVertexArray(this.dynBuf.vao);
    gl.drawArrays(gl.TRIANGLES, 0, this._dynVertCount);

    // PASS 2: Main Opaque Studio Lighting Pass
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, pw, ph);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    gl.useProgram(this.mainProg);
    gl.uniformMatrix4fv(this.uMain.uVP, false, VP);
    gl.uniformMatrix4fv(this.uMain.uLightVP, false, lightVP);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
    gl.uniform1i(this.uMain.uShadowMap, 0);
    gl.uniform3fv(this.uMain.uCamPos, camPos);
    gl.uniform3fv(this.uMain.uKeyDir, keyDir);
    gl.uniform1f(this.uMain.uWoodMode, this.wood === "maple" ? 2.0 : 0.0);
    gl.uniform1i(this.uMain.uMaxFrets, this.frets);
    gl.uniform4fv(this.uMain.uContacts, info.contacts);
    gl.uniform1f(this.uMain.uPassAlpha, 1.0);

    const fretWxArr = new Float32Array(26);
    for (let i = 0; i <= this.frets; i++) fretWxArr[i] = this.wxFromMm(this.fretMm(i));
    gl.uniform1fv(this.uMain.uFretWx, fretWxArr);
    gl.uniform1fv(this.uMain.uActiveFretMask, info.activeFretMask);

    // PASS 2A: Opaque Guitar + Hardware + Strings + Anatomical Skin Hand
    gl.disable(gl.BLEND);
    gl.depthMask(true);
    gl.depthFunc(gl.LESS);
    gl.bindVertexArray(this.staticBuf.vao);
    gl.drawArrays(gl.TRIANGLES, 0, this._staticVertCount);
    gl.bindVertexArray(this.dynBuf.vao);
    gl.drawArrays(gl.TRIANGLES, 0, this._dynVertCount);

    // PASS 2B: Active Vibrating String Luminous Glow Aura (non-premultiplied alpha, occluded by opaque hand)
    if (this._auraVertCount > 0) {
      gl.enable(gl.BLEND);
      gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.depthFunc(gl.LEQUAL);
      gl.uniform1f(this.uMain.uPassAlpha, this.wood === "maple" ? 0.38 : 0.22);
      gl.bindVertexArray(this.auraBuf.vao);
      gl.drawArrays(gl.TRIANGLES, 0, this._auraVertCount);
      gl.depthMask(true);
      gl.depthFunc(gl.LESS);
      gl.disable(gl.BLEND);
    }
    gl.bindVertexArray(null);

    // PASS 3: Crisp MVP-projected 2D Vector HUD
    this._drawHUD(VP, rect.width, rect.height, info, tuningMidi);
    return info;
  }

  _drawHUD(VP, w, h, info, tuningMidi) {
    const ctx = this.hudCtx;
    ctx.clearRect(0, 0, w, h);
    if (this.hudMode === "off") return;

    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (let f = 1; f <= this.frets; f++) {
      const isPressed = info.activeFretMask[f] > 0.5;
      const inBox = f >= info.minDispF && f <= info.maxDispF;
      if (!isPressed && !inBox && f % 3 !== 0) continue;

      const xm = (this.fretMm(f - 1) + this.fretMm(f)) * 0.5;
      const hw = this.halfNeckMm(xm);
      // Place fret numbers cleanly along the TOP bass (+Y) edge so the hand below never occludes them
      const p = m4Project(VP, this.mmToWorld(xm, hw + 13.0, 0), w, h);
      if (!p.visible || p.x < -12 || p.x > w + 12 || p.y < -12 || p.y > h + 12) continue;
      ctx.font = isPressed
        ? "800 12px ui-monospace, monospace"
        : inBox
        ? "700 11.5px ui-monospace, monospace"
        : "700 10.5px ui-monospace, monospace";
      ctx.lineWidth = 3.2;
      ctx.strokeStyle = "rgba(7, 11, 19, 0.92)";
      ctx.strokeText(String(f), p.x, p.y);
      ctx.fillStyle = isPressed ? "#38bdf8" : inBox ? "#e2e8f0" : "#cbd5e1";
      ctx.fillText(String(f), p.x, p.y);
    }

    if (!this.compact && this.hudMode === "detailed") {
      ctx.font = "700 11px ui-monospace, monospace";
      for (let s = 0; s < 6; s++) {
        const yMm = this.strYMm(s, 0);
        const p = m4Project(VP, this.mmToWorld(-22, yMm, 3), w, h);
        if (!p.visible) continue;
        ctx.fillStyle = s === 5 ? "#fdba74" : "#94a3b8";
        ctx.fillText(`${s + 1}${NOTE_NAMES[((tuningMidi[s] % 12) + 12) % 12]}`, p.x, p.y);
      }
    }

    if (this.hudMode === "detailed" || (this.compact && this.hudMode !== "off")) {
      info.badgeAnchors.forEach((b) => {
        const p = m4Project(VP, b.pos, w, h);
        if (!p.visible || p.x < 10 || p.x > w - 10 || p.y < 10 || p.y > h - 10) return;
        const col = FINGER_COLORS_HEX[b.id];
        const r = b.isActive ? (this.compact ? 8.5 : 10.5) : this.compact ? 7 : 8.5;
        ctx.beginPath();
        ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
        ctx.fillStyle = b.isActive ? col : "rgba(15, 23, 42, 0.82)";
        ctx.fill();
        ctx.lineWidth = b.isActive ? 1.8 : 1.2;
        ctx.strokeStyle = col;
        ctx.stroke();
        ctx.fillStyle = b.isActive ? "#090d16" : col;
        ctx.font = b.isActive ? "800 11px sans-serif" : "700 10px sans-serif";
        ctx.fillText(String(b.id), p.x, p.y + 0.5);
      });
    }

    if (!this.compact && this.hudMode === "detailed" && info.thumbPos) {
      const p = m4Project(VP, [info.thumbPos[0], info.thumbPos[1] + 44, info.thumbPos[2] + 8], w, h);
      if (p.visible && p.x > 46 && p.x < w - 46 && p.y > 16 && p.y < h - 16) {
        const txt = info.thumbRearPad ? "엄지 넥 뒤 지지" : "6E 상단 엄지 지지";
        ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
        ctx.strokeStyle = "rgba(251, 146, 60, 0.6)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.roundRect(p.x - 52, p.y - 10, 104, 20, 10);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#fdba74";
        ctx.font = "700 11px sans-serif";
        ctx.fillText(txt, p.x, p.y + 0.5);
      }
    }
  }
}
