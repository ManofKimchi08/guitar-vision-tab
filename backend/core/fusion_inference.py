"""5-tier multimodal audio-visual fusion & missing-part inference engine (Viterbi solver)."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .models import (
    STANDARD_TUNING_MIDI,
    TUNING_LABELS,
    TUNING_PRESETS,
    ChordTimelineItem,
    FretAlternative,
    PreflightReport,
    TabNoteEvent,
    VisionOverlayFrame,
    format_tuning_notes,
    open_map_to_midi_list,
    resolve_open_tuning_map,
)
from .vision_fretboard import FretboardTracker
from .vision_hands import HandTracker

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Pitch-class interval sets for chord symbol recognition
CHORD_TEMPLATES: List[Tuple[str, set[int]]] = [
    ("", {0, 4, 7}),
    ("m", {0, 3, 7}),
    ("5", {0, 7}),
    ("7", {0, 4, 7, 10}),
    ("maj7", {0, 4, 7, 11}),
    ("m7", {0, 3, 7, 10}),
    ("sus4", {0, 5, 7}),
    ("sus2", {0, 2, 7}),
    ("add9", {0, 2, 4, 7}),
    ("dim", {0, 3, 6}),
    ("m7b5", {0, 3, 6, 10}),
    ("aug", {0, 4, 8}),
]


def midi_to_name(midi: int) -> str:
    octave = (midi // 12) - 1
    return f"{NOTE_NAMES[midi % 12]}{octave}"


def recognize_chord_name(midi_pitches: List[int]) -> Optional[str]:
    if len(midi_pitches) < 2:
        return None
    pcs = sorted({p % 12 for p in midi_pitches})
    if len(pcs) < 2:
        return None
    bass_pc = min(midi_pitches) % 12

    best_score = -999.0
    best_name: Optional[str] = None
    for root in pcs:
        rel = {(pc - root) % 12 for pc in pcs}
        for suffix, tmpl in CHORD_TEMPLATES:
            matched = len(rel & tmpl)
            extra = len(rel - tmpl)
            missing = len(tmpl - rel)
            score = matched * 2.0 - extra * 1.4 - missing * 0.8
            if root == bass_pc:
                score += 1.2
            if score > best_score:
                best_score = score
                name = f"{NOTE_NAMES[root]}{suffix}"
                if root != bass_pc and suffix not in ("5",):
                    name = f"{name}/{NOTE_NAMES[bass_pc]}"
                best_name = name

    return best_name if best_score >= 2.2 else None


def candidates_for_pitch(
    midi_pitch: int,
    tuning: str = "standard",
    capo: int = 0,
    max_fret: int = 22,
    open_map: Optional[Dict[int, int]] = None,
) -> List[Tuple[int, int]]:
    """Return playable (string [1..6], relative_fret [0..max_fret]) pairs satisfying open_midi[s] + capo + fret == pitch."""
    omap = open_map if open_map is not None else resolve_open_tuning_map(tuning)
    pairs: List[Tuple[int, int]] = []
    for s in range(1, 7):
        rel_fret = midi_pitch - (omap[s] + capo)
        if 0 <= rel_fret <= max_fret:
            pairs.append((s, rel_fret))

    # Clamp octave if note falls out of active tuning range
    if not pairs:
        min_midi = min(omap.values()) + capo
        max_midi = max(omap.values()) + capo + max_fret
        adjusted = midi_pitch
        while adjusted < min_midi:
            adjusted += 12
        while adjusted > max_midi:
            adjusted -= 12
        for s in range(1, 7):
            rel_fret = adjusted - (omap[s] + capo)
            if 0 <= rel_fret <= max_fret:
                pairs.append((s, rel_fret))
    return pairs


def _extract_hand_hints(
    raw_hands: List[List[List[float]]],
    demo_hint: Optional[Dict[str, Any]],
    img_height: int,
    img_width: int,
) -> Tuple[Optional[List[float]], Optional[List[List[Tuple[float, float]]]]]:
    if raw_hands:
        pts_groups = [
            [(pts[lm_idx][0] * img_width, pts[lm_idx][1] * img_height) for lm_idx in (8, 12, 16, 20)]
            for pts in raw_hands
        ]
        ys = [y for grp in pts_groups for _x, y in grp]
        return ys, pts_groups
    if demo_hint and demo_hint.get("left_hand"):
        lh_demo = demo_hint["left_hand"]
        grp = [(lh_demo[lm_idx][0] * img_width, lh_demo[lm_idx][1] * img_height) for lm_idx in (8, 12, 16, 20)]
        return [y for _x, y in grp], [grp]
    return None, None


def extract_video_observations(
    session_dir: Path,
    left_handed: bool = False,
    manual_quad: Optional[List[List[float]]] = None,
    manual_ref_fret: int = 12,
    sample_fps: float = 15.0,
) -> Tuple[List[Dict[str, Any]], List[VisionOverlayFrame]]:
    """Track fretboard & hands across the video at sample_fps."""
    video_path = session_dir / "video.mp4"
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps / max(1.0, sample_fps))))

    demo_lm_path = session_dir / "demo_landmarks.json"
    demo_lm_data = json.loads(demo_lm_path.read_text(encoding="utf-8")) if demo_lm_path.exists() else None

    fb_tracker = FretboardTracker(manual_quad=manual_quad, ref_fret=manual_ref_fret)
    hand_tracker = HandTracker()

    observations: List[Dict[str, Any]] = []
    overlays: List[VisionOverlayFrame] = []

    try:
        # Multi-frame consensus initialization before main tracking loop (stops at first cut)
        if manual_quad is None and total_frames > 0:
            init_indices = np.linspace(0, max(0, total_frames - 1), num=min(16, max(1, total_frames)), dtype=int)
            init_samples: List[Tuple[Any, ...]] = []
            for s_idx in init_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(s_idx))
                ok_s, s_frame = cap.read()
                if not ok_s or s_frame is None:
                    continue
                s_t = round(int(s_idx) / max(1.0, fps), 3)
                s_demo = min(demo_lm_data, key=lambda d: abs(d["time_sec"] - s_t)) if demo_lm_data else None
                s_hands = hand_tracker.detect_raw_hands(s_frame)
                s_hints, s_hint_pts = _extract_hand_hints(s_hands, s_demo, s_frame.shape[0], s_frame.shape[1])
                init_samples.append((s_frame, s_hints, s_hint_pts))
            fb_tracker.initialize_consensus(init_samples)

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        for fidx in range(0, max(1, total_frames)):
            if not cap.grab():
                break
            if fidx % step != 0:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                break
            t_sec = round(fidx / max(1.0, fps), 3)

            demo_hint = None
            if demo_lm_data:
                demo_hint = min(demo_lm_data, key=lambda d: abs(d["time_sec"] - t_sec))

            raw_hands = hand_tracker.detect_raw_hands(frame)
            hand_hint_ys, hand_hint_pts = _extract_hand_hints(raw_hands, demo_hint, frame.shape[0], frame.shape[1])

            fb_res = fb_tracker.update(frame, hand_hint_ys=hand_hint_ys, hand_hint_pts=hand_hint_pts)
            if fb_res["is_cut"]:
                hand_tracker.reset_temporal_state()

            grid = fb_res.get("grid")
            H_img_to_norm = grid["H_img_to_norm"] if grid is not None else None
            partial_12tet = bool(fb_res.get("partial_12tet", False))
            is_partial = fb_res["visibility"] == "partial" and not partial_12tet

            h_res = hand_tracker.detect_frame(
                frame,
                fretboard_quad=fb_res.get("quad"),
                H_img_to_norm=H_img_to_norm,
                left_handed=left_handed,
                ref_fret=manual_ref_fret,
                is_partial=is_partial,
                demo_hint=demo_hint,
                precomputed_mp_hands=raw_hands,
                locked_nut_on_right=fb_tracker.locked_nut_on_right,
            )

            obs = {
                "time_sec": t_sec,
                "shot_id": int(fb_res.get("shot_id", 0)),
                "visibility": fb_res["visibility"],
                "partial_12tet": partial_12tet,
                "is_cut": fb_res["is_cut"],
                "fretting_fingers": h_res["fretting_fingers"],
                "active_fret_window": h_res["active_fret_window"],
                "is_barre": h_res["is_barre"],
                "detected_stroke": h_res["detected_stroke"],
                "visual_palm_mute": h_res["visual_palm_mute"],
                "has_left_hand": h_res["left_hand"] is not None,
                "has_right_hand": h_res["right_hand"] is not None,
            }
            observations.append(obs)

            overlays.append(VisionOverlayFrame(
                time_sec=t_sec,
                fretboard_quad=fb_res.get("quad"),
                fret_lines=grid["fret_lines"] if grid else [],
                string_lines=grid["string_lines"] if grid else [],
                left_hand_landmarks=h_res["left_hand"],
                right_hand_landmarks=h_res["right_hand"],
                active_fret_window=h_res["active_fret_window"],
                is_barre=h_res["is_barre"],
                detected_stroke=h_res["detected_stroke"],  # type: ignore[arg-type]
                visibility_mode=fb_res["visibility"],
            ))
    finally:
        cap.release()
        hand_tracker.close()

    return observations, overlays


def _calibrate_partial_fret_offset(
    slices: List[List[Dict[str, Any]]],
    observations: List[Dict[str, Any]],
    tuning: str,
    capo: int,
    open_map: Optional[Dict[int, int]] = None,
) -> int:
    """When fretboard is partial, match clean single notes against relative visual finger slots to vote for fret offset."""
    if not observations:
        return 0
    votes: List[int] = []
    for sl in slices:
        if len(sl) != 1:
            continue
        n = sl[0]
        obs = min(observations, key=lambda o: abs(o["time_sec"] - n["start_sec"]))
        if abs(obs["time_sec"] - n["start_sec"]) > 0.20 or not obs["fretting_fingers"]:
            continue
        vis_slot = float(np.mean([ff["fret"] for ff in obs["fretting_fingers"]]))
        for _s, real_fret in candidates_for_pitch(n["midi_pitch"], tuning, capo, open_map=open_map):
            if real_fret > 0:
                offset = int(round(real_fret - vis_slot))
                if 0 <= offset <= 15:
                    votes.append(offset)
    if not votes:
        return 0
    vals, counts = np.unique(votes, return_counts=True)
    return int(vals[int(np.argmax(counts))])


def _apply_shot_fret_shift(
    shot_obs_indices: List[int],
    delta: float,
    observations: List[Dict[str, Any]],
    overlays: List[VisionOverlayFrame],
    mark_calibrated: bool = True,
) -> None:
    for idx in shot_obs_indices:
        obs = observations[idx]
        if mark_calibrated:
            obs["_calibrated"] = True
        if idx < len(overlays):
            overlays[idx].fret_offset = int(round(overlays[idx].fret_offset + delta))
        if not obs.get("fretting_fingers"):
            continue
        new_frets: List[int] = []
        for ff in obs["fretting_fingers"]:
            base_f = float(ff.get("played_fret_float", ff["fret"]))
            shifted = float(np.clip(base_f + delta, 0.0, 24.0))
            ff["played_fret_float"] = shifted
            ff["fret"] = int(np.clip(round(shifted), 0, 24))
            new_frets.append(ff["fret"])
        if new_frets:
            win = (max(1, min(new_frets) - 1), min(24, max(new_frets) + 1))
            obs["active_fret_window"] = win
            if idx < len(overlays):
                overlays[idx].active_fret_window = win


def _calibrate_shot_fret_offsets(
    slices: List[List[Dict[str, Any]]],
    slice_states: List[List[List[Tuple[int, int]]]],
    observations: List[Dict[str, Any]],
    overlays: List[VisionOverlayFrame],
    capo: int = 0,
) -> None:
    """Calibrate fret offsets independently per shot_id (handles headless cutoffs, multi-cuts, and capo)."""
    if not observations or not slices:
        return

    shot_to_indices: Dict[int, List[int]] = {}
    for idx, obs in enumerate(observations):
        sid = int(obs.get("shot_id", 0))
        shot_to_indices.setdefault(sid, []).append(idx)

    for sid, idxs in shot_to_indices.items():
        shot_obs = [observations[i] for i in idxs]
        vis_counts = {"full": 0, "partial": 0, "none": 0}
        for o in shot_obs:
            v = o.get("visibility", "none")
            vis_counts[v if v in vis_counts else "none"] += 1
        dom_vis = "partial" if (vis_counts["partial"] > vis_counts["full"] and vis_counts["partial"] > 0) else (
            "full" if vis_counts["full"] > 0 else "none"
        )
        if dom_vis == "none":
            continue

        cal_pairs: List[Tuple[List[List[Tuple[int, int]]], List[Dict[str, Any]]]] = []
        for t_idx, sl in enumerate(slices):
            t0 = sl[0]["start_sec"]
            nearest = min(shot_obs, key=lambda o: abs(o["time_sec"] - t0))
            if abs(nearest["time_sec"] - t0) > 0.20:
                continue
            if nearest.get("visibility") != dom_vis or not nearest.get("fretting_fingers"):
                continue
            fretted_states = [st for st in slice_states[t_idx] if any(f > 0 for _s, f in st)]
            if fretted_states:
                cal_pairs.append((fretted_states, nearest["fretting_fingers"]))

        if dom_vis == "partial":
            if not cal_pairs:
                continue
            best_delta = 0.0
            best_obj = 1e9
            for delta_int in range(0, 15):
                delta = float(delta_int)
                losses = _eval_calibration_losses(cal_pairs, delta)
                if not losses:
                    continue
                obj = float(np.median(losses)) + 0.06 * delta
                if obj < best_obj:
                    best_obj = obj
                    best_delta = delta
            _apply_shot_fret_shift(idxs, best_delta, observations, overlays, mark_calibrated=True)
        else:
            if len(cal_pairs) < 5:
                continue
            cand_deltas = sorted(
                set([round(float(d), 2) for d in np.arange(-4.0, 4.5, 0.5)] + ([-float(capo)] if capo > 0 else []))
            )
            best_delta = 0.0
            best_obj = 1e9
            for delta in cand_deltas:
                losses = _eval_calibration_losses(cal_pairs, delta)
                if not losses:
                    continue
                prior_dist = abs(delta + capo) if (capo > 0 and abs(delta + capo) < 1.5) else abs(delta)
                obj = float(np.median(losses)) + 0.18 * prior_dist
                if obj < best_obj:
                    best_obj = obj
                    best_delta = delta
            if abs(best_delta) >= 0.5:
                _apply_shot_fret_shift(idxs, best_delta, observations, overlays, mark_calibrated=True)


def _eval_calibration_losses(
    cal_pairs: List[Tuple[List[List[Tuple[int, int]]], List[Dict[str, Any]]]],
    delta: float,
) -> List[float]:
    losses: List[float] = []
    for fretted_states, tips in cal_pairs:
        min_loss = 1e9
        for st in fretted_states:
            note_dists = []
            for s, f in st:
                if f <= 0:
                    continue
                d_tip = min(
                    0.65 * abs(s - float(tip.get("string_float", tip["string"])))
                    + abs(f - (float(tip.get("played_fret_float", tip["fret"])) + delta))
                    for tip in tips
                )
                note_dists.append(d_tip)
            if note_dists:
                st_loss = float(np.mean(note_dists))
                if st_loss < min_loss:
                    min_loss = st_loss
        if min_loss < 1e8:
            losses.append(min_loss)
    return losses


def estimate_tuning_multimodal(
    slices: List[List[Dict[str, Any]]],
    observations: List[Dict[str, Any]],
    capo: int = 0,
) -> Dict[str, Any]:
    """Infer 6-string guitar tuning jointly from sub-bass audio range + full-neck fingertip alignments."""
    prior_map = {
        "standard": 0.00,
        "drop_d": 0.16,
        "half_step_down": 0.16,
        "full_step_down": 0.16,
        "drop_c": 0.16,
        "dadgad": 0.22,
        "open_d": 0.22,
        "open_g": 0.22,
        "facgce": 0.22,
    }

    best_key = "standard"
    best_total = 1e12
    n_slices = max(1, len(slices))

    for p_key, p_map in TUNING_PRESETS.items():
        min_open = min(p_map.values()) + capo
        bass_pen = 0.0
        for sl in slices:
            for n in sl:
                if n.get("amplitude", 0.0) >= 0.25 and n.get("duration_sec", 0.0) >= 0.10:
                    if n["midi_pitch"] < min_open:
                        bass_pen += 4.5 * float(n["amplitude"])

        align_total = 0.0
        for sl in slices:
            t0 = sl[0]["start_sec"]
            obs = min(observations, key=lambda o: abs(o["time_sec"] - t0)) if observations else None
            has_full_tips = bool(
                obs
                and abs(obs["time_sec"] - t0) <= 0.22
                and obs.get("visibility") == "full"
                and obs.get("has_left_hand")
                and obs.get("fretting_fingers")
            )
            states = _enumerate_slice_assignments(sl, p_key, capo, open_map=p_map)
            if has_full_tips and obs is not None:
                tips = obs["fretting_fingers"]
                min_st = 1e9
                for st in states:
                    loss = 0.0
                    for s, f in st:
                        if f == 0:
                            same_str_pressed = any(
                                abs(s - float(t.get("string_float", t["string"]))) <= 0.45
                                and float(t.get("played_fret_float", t["fret"])) >= 1.3
                                for t in tips
                            )
                            single_note_contradiction = (
                                len(st) == 1
                                and any(float(t.get("played_fret_float", t["fret"])) >= 1.3 for t in tips)
                            )
                            if same_str_pressed or single_note_contradiction:
                                loss += 1.8
                        else:
                            d = min(
                                0.70 * abs(s - float(t.get("string_float", t["string"])))
                                + abs(f - float(t.get("played_fret_float", t["fret"])))
                                for t in tips
                            )
                            loss += d
                    if loss < min_st:
                        min_st = loss
                align_total += min_st
            else:
                min_ergo = 1e9
                for st in states:
                    fretted = [f for _s, f in st if f > 0]
                    span = (max(fretted) - min(fretted)) if fretted else 0
                    ergo = 0.25 * span + sum(-0.18 for _s, f in st if f == 0)
                    if ergo < min_ergo:
                        min_ergo = ergo
                align_total += max(0.0, min_ergo)

        total = bass_pen + align_total + prior_map.get(p_key, 0.22) * n_slices
        if total < best_total:
            best_total = total
            best_key = p_key

    best_map = dict(TUNING_PRESETS[best_key])

    # Per-string custom residual check on unambiguous full-neck single notes
    per_string_votes: Dict[int, List[int]] = {s: [] for s in range(1, 7)}
    std_map = TUNING_PRESETS["standard"]
    for sl in slices:
        if len(sl) != 1 or not observations:
            continue
        t0 = sl[0]["start_sec"]
        obs = min(observations, key=lambda o: abs(o["time_sec"] - t0))
        if abs(obs["time_sec"] - t0) > 0.20 or obs.get("visibility") != "full" or not obs.get("fretting_fingers"):
            continue
        tips = obs["fretting_fingers"]
        if len(tips) == 1:
            tip = tips[0]
            sf = float(tip.get("string_float", tip["string"]))
            sr = int(np.clip(round(sf), 1, 6))
            fr = int(tip["fret"])
            if abs(sr - sf) <= 0.35 and 1 <= fr <= 15:
                implied = int(sl[0]["midi_pitch"]) - capo - fr
                if abs(implied - std_map[sr]) <= 5:
                    per_string_votes[sr].append(implied)

    modified = False
    for s in range(1, 7):
        vs = per_string_votes[s]
        if len(vs) < 4:
            continue
        vals, counts = np.unique(vs, return_counts=True)
        top_idx = int(np.argmax(counts))
        modal_open = int(vals[top_idx])
        if (counts[top_idx] / len(vs)) >= 0.70 and modal_open != best_map[s]:
            best_map[s] = modal_open
            modified = True

    midi_list = open_map_to_midi_list(best_map)
    if modified:
        matched_preset = next((k for k, pm in TUNING_PRESETS.items() if pm == best_map), None)
        if matched_preset:
            return {
                "tuning": matched_preset,
                "open_map": best_map,
                "midi_list": midi_list,
                "label": TUNING_LABELS[matched_preset],
            }
        return {
            "tuning": "custom",
            "open_map": best_map,
            "midi_list": midi_list,
            "label": f"Custom ({format_tuning_notes(midi_list)})",
        }

    return {
        "tuning": best_key,
        "open_map": best_map,
        "midi_list": midi_list,
        "label": TUNING_LABELS[best_key],
    }


def _interpolate_anchor_frets(observations: List[Dict[str, Any]]) -> List[Optional[float]]:
    """Temporally interpolate left-hand fret centroid across cutaway/occluded frames."""
    anchors: List[Optional[float]] = []
    for obs in observations:
        if obs["has_left_hand"] and obs["fretting_fingers"]:
            fretted = [ff["fret"] for ff in obs["fretting_fingers"] if ff["fret"] > 0]
            anchors.append(float(np.mean(fretted)) if fretted else 2.0)
        else:
            anchors.append(None)

    # Linear interpolation over None gaps
    known = [(i, v) for i, v in enumerate(anchors) if v is not None]
    if not known:
        return anchors
    for i in range(len(anchors)):
        if anchors[i] is not None:
            continue
        prev_k = [k for k in known if k[0] < i]
        next_k = [k for k in known if k[0] > i]
        if prev_k and next_k:
            i0, v0 = prev_k[-1]
            i1, v1 = next_k[0]
            ratio = (i - i0) / max(1, i1 - i0)
            anchors[i] = round(v0 + ratio * (v1 - v0), 2)
        elif prev_k:
            anchors[i] = prev_k[-1][1]
        elif next_k:
            anchors[i] = next_k[0][1]
    return anchors


def _enumerate_slice_assignments(
    slice_notes: List[Dict[str, Any]],
    tuning: str = "standard",
    capo: int = 0,
    open_map: Optional[Dict[int, int]] = None,
) -> List[List[Tuple[int, int]]]:
    """Generate valid (string, fret) assignments for simultaneous notes (no string collisions, playable span)."""
    # Cap simultaneous polyphony at 6 strings by highest amplitude
    ordered_idx = sorted(range(len(slice_notes)), key=lambda i: -slice_notes[i]["amplitude"])
    if len(slice_notes) > 6:
        ordered_idx = ordered_idx[:6]

    active_cands = [
        candidates_for_pitch(slice_notes[i]["midi_pitch"], tuning, capo, open_map=open_map)
        for i in sorted(ordered_idx)
    ]
    valid: List[List[Tuple[int, int]]] = []

    def backtrack(pos: int, used_strings: set[int], cur: List[Tuple[int, int]]) -> None:
        if len(valid) >= 48:
            return
        if pos == len(active_cands):
            fretted = [f for _s, f in cur if f > 0]
            if not fretted or (max(fretted) - min(fretted) <= 5):
                valid.append(list(cur))
            return
        for s, f in active_cands[pos]:
            if s in used_strings:
                continue
            used_strings.add(s)
            cur.append((s, f))
            backtrack(pos + 1, used_strings, cur)
            cur.pop()
            used_strings.remove(s)

    backtrack(0, set(), [])

    # Fallback if strict span<=5 yielded nothing (e.g., wide arpeggio merged into one slice)
    if not valid:
        used: set[int] = set()
        greedy: List[Tuple[int, int]] = []
        for cands in active_cands:
            pick = next((c for c in cands if c[0] not in used), cands[0])
            used.add(pick[0])
            greedy.append(pick)
        valid.append(greedy)

    return valid


def _assign_ergonomic_fingers(assign: List[Tuple[int, int]], is_barre: bool = False) -> List[int]:
    fretted = sorted({f for _s, f in assign if f > 0})
    if not fretted:
        return [0] * len(assign)
    base_f = fretted[0]
    fingers: List[int] = []
    for _s, f in assign:
        if f == 0:
            fingers.append(0)
        elif is_barre and f == base_f:
            fingers.append(1)
        else:
            fingers.append(int(np.clip(1 + (f - base_f), 1, 4)))
    return fingers


def fuse_audio_and_vision(
    session_id: str,
    audio_data: Dict[str, Any],
    observations: List[Dict[str, Any]],
    overlays: List[VisionOverlayFrame],
    preflight: Optional[PreflightReport],
    tuning: str = "standard",
    custom_tuning_midi: Optional[List[int]] = None,
    capo: int = 0,
    left_handed: bool = False,
    bpm: Optional[float] = None,
) -> Dict[str, Any]:
    """Combine audio note events and visual hand/fretboard tracking via 5-tier Viterbi optimization."""
    raw_notes = sorted(audio_data.get("notes", []), key=lambda n: (n["start_sec"], n["midi_pitch"]))
    effective_bpm = float(bpm or audio_data.get("bpm") or 120.0)

    # Group into 38ms simultaneous chord/note slices
    slices: List[List[Dict[str, Any]]] = []
    for n in raw_notes:
        if not slices or abs(n["start_sec"] - slices[-1][0]["start_sec"]) > 0.038:
            slices.append([n])
        else:
            slices[-1].append(n)

    if not slices:
        fallback_map = resolve_open_tuning_map("standard" if tuning == "auto" else tuning, custom_tuning_midi)
        fallback_midi = open_map_to_midi_list(fallback_map)
        resolved_t = "standard" if tuning == "auto" else tuning
        return {
            "notes": [],
            "chords_timeline": [],
            "inferred_note_count": 0,
            "total_note_count": 0,
            "resolved_tuning": resolved_t,
            "tuning_label": TUNING_LABELS.get(resolved_t, f"Custom ({format_tuning_notes(fallback_midi)})"),
            "tuning_midi": fallback_midi,
            "tuning_auto_detected": (tuning == "auto"),
        }

    # Resolve tuning (multimodal auto-detection vs preset vs 6-string custom)
    tuning_auto_detected = False
    if tuning == "auto":
        tuning_auto_detected = True
        est = estimate_tuning_multimodal(slices, observations, capo=capo)
        resolved_tuning = str(est["tuning"])
        open_map = est["open_map"]
        tuning_midi = list(est["midi_list"])
        tuning_label = str(est["label"])
    elif tuning == "custom" and custom_tuning_midi and len(custom_tuning_midi) == 6:
        open_map = resolve_open_tuning_map("custom", custom_tuning_midi)
        tuning_midi = open_map_to_midi_list(open_map)
        resolved_tuning = next((k for k, pm in TUNING_PRESETS.items() if pm == open_map), "custom")
        tuning_label = TUNING_LABELS[resolved_tuning] if resolved_tuning != "custom" else f"Custom ({format_tuning_notes(tuning_midi)})"
    else:
        resolved_tuning = tuning if tuning in TUNING_PRESETS else "standard"
        open_map = resolve_open_tuning_map(resolved_tuning, custom_tuning_midi)
        tuning_midi = open_map_to_midi_list(open_map)
        tuning_label = TUNING_LABELS.get(resolved_tuning, f"Custom ({format_tuning_notes(tuning_midi)})")

    partial_mode = bool(preflight and preflight.fretboard_visibility == "partial")
    slice_states: List[List[List[Tuple[int, int]]]] = [
        _enumerate_slice_assignments(sl, resolved_tuning, capo, open_map=open_map) for sl in slices
    ]

    # Per-shot fret offset calibration (handles multi-cut shots, headless cutoffs, and capo)
    _calibrate_shot_fret_offsets(slices, slice_states, observations, overlays, capo=capo)
    partial_offset = _calibrate_partial_fret_offset(slices, observations, resolved_tuning, capo, open_map=open_map) if partial_mode else 0

    interp_anchors = _interpolate_anchor_frets(observations)

    # Precompute observation matched to each slice
    slice_obs: List[Optional[Dict[str, Any]]] = []
    slice_anchors: List[Optional[float]] = []
    for sl in slices:
        t0 = sl[0]["start_sec"]
        if observations:
            best_i = min(range(len(observations)), key=lambda idx: abs(observations[idx]["time_sec"] - t0))
            if abs(observations[best_i]["time_sec"] - t0) <= 0.30:
                slice_obs.append(observations[best_i])
                slice_anchors.append(interp_anchors[best_i])
            else:
                slice_obs.append(None)
                slice_anchors.append(interp_anchors[best_i])
        else:
            slice_obs.append(None)
            slice_anchors.append(None)

    def emission_cost(state: List[Tuple[int, int]], obs: Optional[Dict[str, Any]], anchor: Optional[float]) -> float:
        fretted = [f for _s, f in state if f > 0]
        span = (max(fretted) - min(fretted)) if fretted else 0
        high_fret_pen = sum(0.06 * max(0, f - 12) for _s, f in state)

        has_vis_tips = bool(
            obs and obs["has_left_hand"] and obs["fretting_fingers"] and obs["visibility"] != "none"
        )
        offset = 0 if (obs and obs.get("_calibrated")) else (partial_offset if (obs and obs["visibility"] == "partial") else 0)
        local_pos: Optional[float] = anchor
        if has_vis_tips and obs is not None:
            tip_frets = [float(t.get("played_fret_float", t["fret"])) + offset for t in obs["fretting_fingers"]]
            if tip_frets:
                local_pos = float(np.median(tip_frets))

        if local_pos is not None and local_pos >= 3.8:
            open_bonus = 0.0
            open_pen = sum(1.35 for s, f in state if f == 0 and (s <= 4 or has_vis_tips))
        else:
            open_bonus = sum(-0.32 for _s, f in state if f == 0)
            open_pen = 0.0

        ergo = 0.25 * span + open_bonus + open_pen + high_fret_pen

        if has_vis_tips and obs is not None:
            tips = obs["fretting_fingers"]
            vis_dist = 0.0
            for s, f in state:
                if f == 0:
                    continue
                dists = [
                    abs(s - float(t.get("string_float", t["string"]))) * 0.7
                    + abs(f - (float(t.get("played_fret_float", t["fret"])) + offset))
                    for t in tips
                ]
                vis_dist += min(dists) if dists else 2.5
            return ergo + 1.15 * vis_dist

        if anchor is not None and fretted:
            return ergo + 0.90 * float(np.mean([abs(f - anchor) for f in fretted]))

        return ergo + (0.12 * float(np.mean(fretted)) if fretted else 0.0)

    def transition_cost(prev_state: List[Tuple[int, int]], cur_state: List[Tuple[int, int]], dt_sec: float) -> float:
        pf = [f for _s, f in prev_state if f > 0]
        cf = [f for _s, f in cur_state if f > 0]
        p_cent = float(np.mean(pf)) if pf else 1.5
        c_cent = float(np.mean(cf)) if cf else 1.5
        p_str = float(np.mean([s for s, _f in prev_state]))
        c_str = float(np.mean([s for s, _f in cur_state]))
        time_w = float(np.clip(0.55 / max(0.12, dt_sec), 0.75, 2.1))
        return 0.48 * time_w * abs(c_cent - p_cent) + 0.12 * abs(c_str - p_str)

    # Viterbi dynamic programming across slices
    dp_costs: List[List[float]] = []
    backptr: List[List[int]] = []

    c0 = [emission_cost(st, slice_obs[0], slice_anchors[0]) for st in slice_states[0]]
    dp_costs.append(c0)
    backptr.append([-1] * len(c0))

    for t in range(1, len(slices)):
        dt_sec = max(0.04, float(slices[t][0]["start_sec"] - slices[t - 1][0]["start_sec"]))
        cur_costs: List[float] = []
        cur_bp: List[int] = []
        for j, st_cur in enumerate(slice_states[t]):
            em = emission_cost(st_cur, slice_obs[t], slice_anchors[t])
            best_c = 1e9
            best_prev = 0
            for i, st_prev in enumerate(slice_states[t - 1]):
                cand_c = dp_costs[t - 1][i] + transition_cost(st_prev, st_cur, dt_sec) + em
                if cand_c < best_c:
                    best_c = cand_c
                    best_prev = i
            cur_costs.append(best_c)
            cur_bp.append(best_prev)
        dp_costs.append(cur_costs)
        backptr.append(cur_bp)

    chosen_idx = [0] * len(slices)
    chosen_idx[-1] = int(np.argmin(dp_costs[-1]))
    for t in range(len(slices) - 1, 0, -1):
        chosen_idx[t - 1] = backptr[t][chosen_idx[t]]

    # Build final TabNoteEvents & ChordTimelineItems
    tab_notes: List[TabNoteEvent] = []
    chords_timeline: List[ChordTimelineItem] = []
    beat_sec = 60.0 / max(40.0, effective_bpm)
    inferred_count = 0

    for t_idx, sl in enumerate(slices):
        assign = slice_states[t_idx][chosen_idx[t_idx]]
        obs = slice_obs[t_idx]
        pitches = [n["midi_pitch"] for n in sl[: len(assign)]]
        chord_name = recognize_chord_name(pitches)

        # Determine visibility & inference tier
        has_lh = bool(obs and obs["has_left_hand"] and obs["visibility"] != "none")
        has_rh = bool(obs and obs["has_right_hand"])
        vis_mode = obs["visibility"] if obs else "none"

        if has_lh and vis_mode == "full":
            inf_source = "audio_visual_fused"
            is_inferred = False
            vis_conf = 0.92
        elif has_lh and vis_mode == "partial":
            inf_source = "partial_fret_anchored"
            is_inferred = True
            vis_conf = 0.72
        elif obs and obs.get("is_cut"):
            inf_source = "audio_only_interpolated"
            is_inferred = True
            vis_conf = 0.35
        else:
            inf_source = "missing_left_hand_ergonomic"
            is_inferred = True
            vis_conf = 0.30

        # Stroke resolution: visual right-hand -> audio micro-timing -> beat-grid alternate picking
        stroke = "none"
        if len(assign) >= 2 or sl[0].get("audio_strum") in ("down", "up"):
            if has_rh and obs and obs["detected_stroke"] in ("down", "up"):
                stroke = obs["detected_stroke"]
            elif sl[0].get("audio_strum") in ("down", "up"):
                stroke = sl[0]["audio_strum"]
                if not has_rh and inf_source == "audio_visual_fused":
                    inf_source = "missing_right_hand_microtiming"
                    is_inferred = True
            else:
                beat_pos = (sl[0]["start_sec"] / beat_sec) % 1.0
                stroke = "down" if (beat_pos < 0.28 or beat_pos > 0.72) else "up"
                if not has_rh:
                    inf_source = "missing_right_hand_microtiming" if inf_source == "audio_visual_fused" else inf_source
                    is_inferred = True
        else:
            if has_rh and obs and obs["detected_stroke"] in ("down", "up"):
                stroke = obs["detected_stroke"]
            else:
                beat_pos = (sl[0]["start_sec"] / beat_sec) % 1.0
                stroke = "down" if (beat_pos < 0.28 or beat_pos > 0.72) else "up"

        # Assign fingers
        is_barre = bool(obs and obs.get("is_barre"))
        ergo_fingers = _assign_ergonomic_fingers(assign, is_barre=is_barre)

        if chord_name:
            chords_timeline.append(ChordTimelineItem(
                time_sec=round(sl[0]["start_sec"], 3),
                duration_sec=round(max(n["duration_sec"] for n in sl), 3),
                chord_name=chord_name,
                is_inferred=is_inferred,
            ))

        for k, (s_num, f_num) in enumerate(assign):
            raw = sl[k]
            techniques = list(raw.get("techniques") or [])
            if obs and obs.get("visual_palm_mute") and "palm_mute" not in techniques and f_num <= 7:
                techniques.append("palm_mute")

            # Match nearest detected fingertip if visible
            finger_num = ergo_fingers[k]
            if has_lh and obs and obs["fretting_fingers"] and f_num > 0:
                tip_off = 0 if obs.get("_calibrated") else (partial_offset if vis_mode == "partial" else 0)
                nearest_tip = min(
                    obs["fretting_fingers"],
                    key=lambda tip: abs(tip["string"] - s_num) + abs(tip["fret"] + tip_off - f_num),
                )
                if abs(nearest_tip["string"] - s_num) <= 1 and abs(nearest_tip["fret"] + tip_off - f_num) <= 1:
                    finger_num = int(nearest_tip["finger"])

            all_cands = candidates_for_pitch(raw["midi_pitch"], resolved_tuning, capo, open_map=open_map)
            alts = [FretAlternative(string=cs, fret=cf) for cs, cf in all_cands if not (cs == s_num and cf == f_num)]

            if is_inferred:
                inferred_count += 1

            tab_notes.append(TabNoteEvent(
                id=f"n_{len(tab_notes):04d}_{uuid.uuid4().hex[:4]}",
                time_sec=round(raw["start_sec"], 3),
                duration_sec=round(raw["duration_sec"], 3),
                midi_pitch=raw["midi_pitch"],
                note_name=midi_to_name(raw["midi_pitch"]),
                string=s_num,
                fret=f_num,
                finger=finger_num,
                stroke=stroke,  # type: ignore[arg-type]
                techniques=techniques,
                bend_semitones=float(raw.get("bend_semitones") or 0.0),
                chord_name=chord_name if k == 0 else None,
                confidence=round(min(0.99, max(0.35, raw["amplitude"] + 0.25)), 2),
                visual_confidence=round(vis_conf, 2),
                is_inferred=is_inferred,
                inference_source=inf_source,
                alternatives=alts,
            ))

    return {
        "notes": tab_notes,
        "chords_timeline": chords_timeline,
        "inferred_note_count": inferred_count,
        "total_note_count": len(tab_notes),
        "resolved_tuning": resolved_tuning,
        "tuning_label": tuning_label,
        "tuning_midi": tuning_midi,
        "tuning_auto_detected": tuning_auto_detected,
    }
