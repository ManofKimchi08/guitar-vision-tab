"""Multi-format score exporters: AlphaTex, Guitar Pro (.gp5), MusicXML, PDF, and MIDI."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import guitarpro  # type: ignore
import pretty_midi  # type: ignore
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from .models import TabNoteEvent, TranscriptionResult, resolve_open_tuning_map

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
DURATION_TICKS = 960  # Standard quarter note ticks


def _gp_safe_str(val: str, fallback: str = "GuitarVisionTab") -> str:
    cleaned = val.encode("cp1252", errors="ignore").decode("cp1252").strip()
    return cleaned or fallback


def _midi_to_spn(midi: int) -> Tuple[str, int]:
    octave = (midi // 12) - 1
    return NOTE_NAMES[midi % 12], octave


def _group_notes_by_slice(notes: List[TabNoteEvent]) -> List[List[TabNoteEvent]]:
    ordered = sorted(notes, key=lambda n: (n.time_sec, -n.string))
    groups: List[List[TabNoteEvent]] = []
    for n in ordered:
        if not groups or abs(n.time_sec - groups[-1][0].time_sec) > 0.045:
            groups.append([n])
        else:
            groups[-1].append(n)

    # Deduplicate by string within each slice (user_edited first, then higher confidence)
    deduped_groups: List[List[TabNoteEvent]] = []
    for grp in groups:
        ranked = sorted(
            grp,
            key=lambda n: (0 if n.inference_source == "user_edited" else 1, -n.confidence),
        )
        by_string: Dict[int, TabNoteEvent] = {}
        for n in ranked:
            if n.string not in by_string:
                by_string[n.string] = n
        deduped_groups.append(sorted(by_string.values(), key=lambda n: n.string))
    return deduped_groups


def _quantize_grid(result: TranscriptionResult) -> List[List[Dict[str, object]]]:
    """Quantize note slices into 4/4 measures with exact 16th-note durations summing to 16 slots per bar."""
    bpm = max(40.0, float(result.bpm))
    sixteenth_sec = 60.0 / bpm / 4.0
    groups = _group_notes_by_slice(result.notes)

    if not groups:
        return [[{"kind": "rest", "sixteenths": 16, "notes": [], "chord": None, "stroke": "none", "is_inferred": False}]]

    # Map each group to an integer 16th-note slot
    slot_map: Dict[int, List[TabNoteEvent]] = {}
    for grp in groups:
        slot = max(0, int(round(grp[0].time_sec / sixteenth_sec)))
        while slot in slot_map:
            slot += 1
        slot_map[slot] = grp

    max_slot = max(slot_map.keys())
    total_bars = max(1, (max_slot // 16) + 1)

    measures: List[List[Dict[str, object]]] = []
    for bar_idx in range(total_bars):
        bar_start = bar_idx * 16
        bar_end = bar_start + 16
        bar_slots = sorted(s for s in slot_map if bar_start <= s < bar_end)
        events: List[Dict[str, object]] = []

        cursor = bar_start
        for idx, s_pos in enumerate(bar_slots):
            if s_pos > cursor:
                _append_split_durations(events, s_pos - cursor, kind="rest")
                cursor = s_pos

            next_pos = bar_slots[idx + 1] if idx + 1 < len(bar_slots) else bar_end
            grp = slot_map[s_pos]
            est_16 = max(1, int(round(max(n.duration_sec for n in grp) / sixteenth_sec)))
            dur_16 = min(next_pos - s_pos, est_16)
            # Snap to clean rhythmic values (1, 2, 4, 8, 16)
            clean_dur = _nearest_clean_duration(dur_16, max_allowed=next_pos - s_pos)
            chord_lbl = next((n.chord_name for n in grp if n.chord_name), None)
            stroke = grp[0].stroke
            is_inf = any(n.is_inferred for n in grp)
            events.append({
                "kind": "notes",
                "sixteenths": clean_dur,
                "notes": grp,
                "chord": chord_lbl,
                "stroke": stroke,
                "is_inferred": is_inf,
                "start_slot": s_pos,
            })
            cursor = s_pos + clean_dur

        if cursor < bar_end:
            _append_split_durations(events, bar_end - cursor, kind="rest")
        measures.append(events)

    return measures


def _nearest_clean_duration(raw_16: int, max_allowed: int) -> int:
    for val in (16, 8, 4, 2, 1):
        if val <= max_allowed and val <= raw_16:
            return val
    return min(max_allowed, 1) if max_allowed >= 1 else 1


def _append_split_durations(events: List[Dict[str, object]], remaining: int, kind: str) -> None:
    while remaining > 0:
        for val in (16, 8, 4, 2, 1):
            if val <= remaining:
                events.append({
                    "kind": kind,
                    "sixteenths": val,
                    "notes": [],
                    "chord": None,
                    "stroke": "none",
                    "is_inferred": False,
                })
                remaining -= val
                break


def _sixteenths_to_gp_duration(sixteenths: int) -> guitarpro.Duration:
    mapping = {
        16: guitarpro.Duration.whole,
        8: guitarpro.Duration.half,
        4: guitarpro.Duration.quarter,
        2: guitarpro.Duration.eighth,
        1: guitarpro.Duration.sixteenth,
    }
    return guitarpro.Duration(value=mapping.get(sixteenths, guitarpro.Duration.quarter))


def _sixteenths_to_xml_type(sixteenths: int) -> Tuple[str, int]:
    # divisions = 4 per quarter note => 1 sixteenth = 1 division
    mapping = {16: "whole", 8: "half", 4: "quarter", 2: "eighth", 1: "16th"}
    return mapping.get(sixteenths, "quarter"), sixteenths


def to_alphatex(result: TranscriptionResult) -> str:
    """Generate clean AlphaTex representation."""
    open_map = resolve_open_tuning_map(result.tuning, result.tuning_midi)
    tuning_str = " ".join(f"{_midi_to_spn(open_map[s])[0]}{_midi_to_spn(open_map[s])[1]}" for s in range(1, 7))
    safe_title = result.title.replace('"', "'")
    header = (
        f'\\title "{safe_title}"\n'
        f"\\tempo {int(round(result.bpm))}\n"
        f"\\capo {result.capo}\n"
        f"\\tuning {tuning_str}\n.\n"
    )

    measures = _quantize_grid(result)
    bar_strs: List[str] = []
    dur_map = {16: 1, 8: 2, 4: 4, 2: 8, 1: 16}

    for bar in measures:
        tokens: List[str] = []
        for ev in bar:
            d_val = dur_map.get(int(ev["sixteenths"]), 4)
            if ev["kind"] == "rest":
                tokens.append(f"r.{d_val}")
                continue
            grp: List[TabNoteEvent] = ev["notes"]  # type: ignore[assignment]
            note_parts: List[str] = []
            for n in grp:
                effs: List[str] = []
                if "dead_note" in n.techniques:
                    fret_tok = "x"
                else:
                    fret_tok = str(n.fret)
                if "vibrato" in n.techniques:
                    effs.append("v")
                if "hammer_on" in n.techniques or "pull_off" in n.techniques:
                    effs.append("h")
                if "slide_up" in n.techniques or "slide_down" in n.techniques:
                    effs.append("s")
                if "palm_mute" in n.techniques:
                    effs.append("pm")
                eff_block = f"{{{ ' '.join(effs) }}}" if effs else ""
                note_parts.append(f"{fret_tok}.{n.string}{eff_block}")

            chord_tok = f"({' '.join(note_parts)}).{d_val}" if len(note_parts) > 1 else f"{note_parts[0]}.{d_val}"
            beat_effs: List[str] = []
            if ev["chord"]:
                beat_effs.append(f'ch "{ev["chord"]}"')
            if ev["stroke"] == "down":
                beat_effs.append("sd")
            elif ev["stroke"] == "up":
                beat_effs.append("su")
            if beat_effs:
                chord_tok += f" {{{ ' '.join(beat_effs) }}}"
            tokens.append(chord_tok)
        bar_strs.append(" ".join(tokens))

    return header + " |\n".join(bar_strs)


def export_gp5(result: TranscriptionResult, out_path: Path) -> Path:
    """Export transcription to Guitar Pro 5 (.gp5) using PyGuitarPro."""
    song = guitarpro.models.Song()
    song.title = _gp_safe_str(result.title or "GuitarVisionTab", fallback=f"GuitarVisionTab-{result.session_id}")
    song.artist = "GuitarVisionTab AI"
    song.tempo = max(40, min(240, int(round(result.bpm))))

    track = song.tracks[0]
    track.name = "Guitar"
    track.offset = int(result.capo)

    inst_map = {
        "acoustic": 25,
        "electric_clean": 27,
        "electric_high_gain": 30,
    }
    track.channel.instrument = inst_map.get(result.guitar_type, 25)

    open_map = resolve_open_tuning_map(result.tuning, result.tuning_midi)
    track.strings = [
        guitarpro.models.GuitarString(number=s, value=open_map[s])
        for s in range(1, 7)
    ]

    measures_data = _quantize_grid(result)
    song.measureHeaders = []
    track.measures = []

    for bar_idx, bar_events in enumerate(measures_data):
        header = guitarpro.models.MeasureHeader(
            number=bar_idx + 1,
            start=DURATION_TICKS + bar_idx * (DURATION_TICKS * 4),
            timeSignature=guitarpro.models.TimeSignature(
                numerator=4,
                denominator=guitarpro.models.Duration(value=4),
            ),
        )
        song.measureHeaders.append(header)

        measure = guitarpro.models.Measure(track=track, header=header)
        voice = measure.voices[0]
        voice.beats = []

        for ev in bar_events:
            dur = _sixteenths_to_gp_duration(int(ev["sixteenths"]))
            if ev["kind"] == "rest":
                beat = guitarpro.models.Beat(
                    voice=voice,
                    duration=dur,
                    status=guitarpro.models.BeatStatus.rest,
                )
                voice.beats.append(beat)
                continue

            grp: List[TabNoteEvent] = ev["notes"]  # type: ignore[assignment]
            beat_eff = guitarpro.models.BeatEffect()
            if len(grp) >= 2:
                if ev["stroke"] == "down":
                    beat_eff.stroke = guitarpro.models.BeatStroke(
                        direction=guitarpro.models.BeatStrokeDirection.down,
                        value=guitarpro.models.Duration.sixteenth,
                    )
                elif ev["stroke"] == "up":
                    beat_eff.stroke = guitarpro.models.BeatStroke(
                        direction=guitarpro.models.BeatStrokeDirection.up,
                        value=guitarpro.models.Duration.sixteenth,
                    )
            else:
                if ev["stroke"] == "down":
                    beat_eff.pickStroke = guitarpro.models.BeatStrokeDirection.down
                elif ev["stroke"] == "up":
                    beat_eff.pickStroke = guitarpro.models.BeatStrokeDirection.up

            beat = guitarpro.models.Beat(
                voice=voice,
                duration=dur,
                effect=beat_eff,
                status=guitarpro.models.BeatStatus.normal,
            )
            if ev["chord"]:
                beat.text = _gp_safe_str(str(ev["chord"]), fallback="") or None

            for n in grp:
                note_eff = guitarpro.models.NoteEffect()
                if "hammer_on" in n.techniques or "pull_off" in n.techniques:
                    note_eff.hammer = True
                if "vibrato" in n.techniques:
                    note_eff.vibrato = True
                if "palm_mute" in n.techniques:
                    note_eff.palmMute = True
                if "slide_up" in n.techniques or "slide_down" in n.techniques:
                    note_eff.slides = [guitarpro.models.SlideType.shiftSlideTo]
                if "bend" in n.techniques or n.bend_semitones >= 0.5:
                    val = int(round(max(1.0, n.bend_semitones * 2.0) * 50))
                    note_eff.bend = guitarpro.models.BendEffect(
                        type=guitarpro.models.BendType.bend,
                        value=val,
                        points=[
                            guitarpro.models.BendPoint(position=0, value=0, vibrato=False),
                            guitarpro.models.BendPoint(position=6, value=val, vibrato=False),
                            guitarpro.models.BendPoint(position=12, value=val, vibrato=False),
                        ],
                    )
                if n.finger in (1, 2, 3, 4):
                    finger_map = {
                        1: guitarpro.models.Fingering.index,
                        2: guitarpro.models.Fingering.middle,
                        3: guitarpro.models.Fingering.annular,
                        4: guitarpro.models.Fingering.little,
                    }
                    note_eff.leftHandFinger = finger_map[n.finger]

                gp_note = guitarpro.models.Note(
                    beat=beat,
                    value=int(n.fret),
                    string=int(n.string),
                    velocity=int(min(127, max(45, round(n.confidence * 115)))),
                    type=(
                        guitarpro.models.NoteType.dead
                        if "dead_note" in n.techniques
                        else guitarpro.models.NoteType.normal
                    ),
                    effect=note_eff,
                )
                beat.notes.append(gp_note)

            voice.beats.append(beat)
        track.measures.append(measure)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    guitarpro.write(song, str(out_path))
    return out_path


def export_musicxml(result: TranscriptionResult, out_path: Path) -> Path:
    """Export transcription to valid MusicXML 4.0 score-partwise with 6-string TAB technical notation."""
    root = ET.Element("score-partwise", version="4.0")
    work = ET.SubElement(root, "work")
    ET.SubElement(work, "work-title").text = result.title

    part_list = ET.SubElement(root, "part-list")
    score_part = ET.SubElement(part_list, "score-part", id="P1")
    ET.SubElement(score_part, "part-name").text = "Guitar"

    part = ET.SubElement(root, "part", id="P1")
    open_map = resolve_open_tuning_map(result.tuning, result.tuning_midi)
    measures_data = _quantize_grid(result)

    for bar_idx, bar_events in enumerate(measures_data):
        m_el = ET.SubElement(part, "measure", number=str(bar_idx + 1))
        if bar_idx == 0:
            attrs = ET.SubElement(m_el, "attributes")
            ET.SubElement(attrs, "divisions").text = "4"
            time_el = ET.SubElement(attrs, "time")
            ET.SubElement(time_el, "beats").text = "4"
            ET.SubElement(time_el, "beat-type").text = "4"
            clef = ET.SubElement(attrs, "clef")
            ET.SubElement(clef, "sign").text = "TAB"
            ET.SubElement(clef, "line").text = "5"
            sd = ET.SubElement(attrs, "staff-details")
            ET.SubElement(sd, "staff-lines").text = "6"
            for line_num in range(1, 7):
                # MusicXML staff-tuning line 1 = bottom (Low E = string 6), line 6 = top (High E = string 1)
                s_idx = 7 - line_num
                step_full, octv = _midi_to_spn(open_map[s_idx])
                st = ET.SubElement(sd, "staff-tuning", line=str(line_num))
                ET.SubElement(st, "tuning-step").text = step_full[0]
                if "#" in step_full:
                    ET.SubElement(st, "tuning-alter").text = "1"
                ET.SubElement(st, "tuning-octave").text = str(octv)
            if result.capo > 0:
                ET.SubElement(sd, "capo").text = str(result.capo)

            direction = ET.SubElement(m_el, "direction", placement="above")
            dt = ET.SubElement(direction, "direction-type")
            metro = ET.SubElement(dt, "metronome")
            ET.SubElement(metro, "beat-unit").text = "quarter"
            ET.SubElement(metro, "per-minute").text = str(int(round(result.bpm)))

        for ev in bar_events:
            xml_type, xml_dur = _sixteenths_to_xml_type(int(ev["sixteenths"]))
            if ev["kind"] == "rest":
                n_el = ET.SubElement(m_el, "note")
                ET.SubElement(n_el, "rest")
                ET.SubElement(n_el, "duration").text = str(xml_dur)
                ET.SubElement(n_el, "type").text = xml_type
                continue

            if ev["chord"]:
                harm = ET.SubElement(m_el, "harmony")
                r_el = ET.SubElement(harm, "root")
                c_str = str(ev["chord"])
                ET.SubElement(r_el, "root-step").text = c_str[0]
                if len(c_str) > 1 and c_str[1] == "#":
                    ET.SubElement(r_el, "root-alter").text = "1"
                ET.SubElement(harm, "kind").text = "minor" if "m" in c_str and "maj" not in c_str else "major"

            grp: List[TabNoteEvent] = ev["notes"]  # type: ignore[assignment]
            for k, n in enumerate(grp):
                n_el = ET.SubElement(m_el, "note")
                if k > 0:
                    ET.SubElement(n_el, "chord")
                pitch_el = ET.SubElement(n_el, "pitch")
                step_full, octv = _midi_to_spn(n.midi_pitch)
                ET.SubElement(pitch_el, "step").text = step_full[0]
                if "#" in step_full:
                    ET.SubElement(pitch_el, "alter").text = "1"
                ET.SubElement(pitch_el, "octave").text = str(octv)
                ET.SubElement(n_el, "duration").text = str(xml_dur)
                ET.SubElement(n_el, "type").text = xml_type

                notations = ET.SubElement(n_el, "notations")
                tech = ET.SubElement(notations, "technical")
                ET.SubElement(tech, "string").text = str(n.string)
                ET.SubElement(tech, "fret").text = str(n.fret)
                if n.finger in (1, 2, 3, 4):
                    ET.SubElement(tech, "fingering").text = str(n.finger)
                if k == 0 and ev["stroke"] == "down":
                    ET.SubElement(tech, "down-bow")
                elif k == 0 and ev["stroke"] == "up":
                    ET.SubElement(tech, "up-bow")
                if "hammer_on" in n.techniques:
                    ET.SubElement(tech, "hammer-on", type="start").text = "H"
                if "pull_off" in n.techniques:
                    ET.SubElement(tech, "pull-off", type="start").text = "P"
                if "bend" in n.techniques:
                    bend = ET.SubElement(tech, "bend")
                    ET.SubElement(bend, "bend-alter").text = str(max(1.0, n.bend_semitones))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(str(out_path), encoding="utf-8", xml_declaration=True)
    return out_path


def export_pdf(result: TranscriptionResult, out_path: Path) -> Path:
    """Export crisp vector 6-line TAB + chord/technique sheet PDF via ReportLab."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    title_font = "Helvetica-Bold"
    malgun_path = Path(r"C:\Windows\Fonts\malgun.ttf")
    if malgun_path.exists():
        try:
            if "MalgunGothic" not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont("MalgunGothic", str(malgun_path)))
            title_font = "MalgunGothic"
        except Exception:
            title_font = "Helvetica-Bold"

    page_w, page_h = landscape(A4)
    c = canvas.Canvas(str(out_path), pagesize=(page_w, page_h))

    def draw_header(page_num: int) -> float:
        c.setFont(title_font, 14)
        c.setFillColor(colors.HexColor("#111827"))
        safe_title = result.title if title_font == "MalgunGothic" else _gp_safe_str(result.title)
        c.drawString(40, page_h - 38, f"GuitarVisionTab Score - {safe_title}")

        c.setFont("Helvetica", 9.5)
        c.setFillColor(colors.HexColor("#4B5563"))
        meta_line = (
            f"Tempo: {int(round(result.bpm))} BPM  |  Guitar: {result.guitar_type}  |  "
            f"Tuning: {result.tuning} (Capo {result.capo})  |  "
            f"Inferred Notes: {result.inferred_note_count}/{result.total_note_count}  |  Page {page_num}"
        )
        c.drawString(40, page_h - 54, meta_line)

        # Legend
        c.setFillColor(colors.HexColor("#FEF3C7"))
        c.rect(40, page_h - 72, 12, 10, fill=1, stroke=0)
        c.setFillColor(colors.HexColor("#92400E"))
        c.setFont("Helvetica", 8)
        c.drawString(56, page_h - 70, "Shaded amber = Inferred section (partial view / occluded hand / micro-timing strum)")
        return page_h - 102

    measures = _quantize_grid(result)
    bars_per_row = 4
    rows_per_page = 3
    row_height = 148
    left_margin = 45
    usable_w = page_w - 85
    bar_w = usable_w / bars_per_row
    string_gap = 12

    page_num = 1
    y_cursor = draw_header(page_num)

    for row_idx in range(0, len(measures), bars_per_row):
        if row_idx > 0 and (row_idx // bars_per_row) % rows_per_page == 0:
            c.showPage()
            page_num += 1
            y_cursor = draw_header(page_num)

        row_bars = measures[row_idx: row_idx + bars_per_row]
        top_str_y = y_cursor - 24  # string 1 (High E)

        # Draw TAB clef label at row start
        c.setFont("Helvetica-Bold", 9)
        c.setFillColor(colors.HexColor("#1F2937"))
        for idx_ch, ch in enumerate(("T", "A", "B")):
            c.drawString(left_margin - 18, top_str_y - 12 - idx_ch * 16, ch)

        # Draw 6 staff lines across the row
        row_total_w = bar_w * len(row_bars)
        c.setStrokeColor(colors.HexColor("#9CA3AF"))
        c.setLineWidth(0.75)
        for s in range(1, 7):
            sy = top_str_y - (s - 1) * string_gap
            c.line(left_margin, sy, left_margin + row_total_w, sy)

        # Draw bars & notes
        for b_off, bar_events in enumerate(row_bars):
            bx = left_margin + b_off * bar_w
            c.setStrokeColor(colors.HexColor("#374151"))
            c.setLineWidth(1.0)
            c.line(bx, top_str_y, bx, top_str_y - 5 * string_gap)
            c.line(bx + bar_w, top_str_y, bx + bar_w, top_str_y - 5 * string_gap)

            c.setFont("Helvetica", 8)
            c.setFillColor(colors.HexColor("#6B7280"))
            c.drawString(bx + 3, top_str_y + 18, f"M{row_idx + b_off + 1}")

            slot_cursor = 0
            for ev in bar_events:
                s_dur = int(ev["sixteenths"])
                ex = bx + 12 + (slot_cursor / 16.0) * (bar_w - 20)
                ew = max(12.0, (s_dur / 16.0) * (bar_w - 20))
                slot_cursor += s_dur
                if ev["kind"] == "rest":
                    continue

                if ev["is_inferred"]:
                    c.setFillColor(colors.HexColor("#FEF3C7"))
                    c.rect(ex - 6, top_str_y - 5 * string_gap - 4, min(ew, 20), 5 * string_gap + 8, fill=1, stroke=0)

                if ev["chord"]:
                    c.setFont("Helvetica-Bold", 9)
                    c.setFillColor(colors.HexColor("#1D4ED8"))
                    c.drawString(ex - 4, top_str_y + 18, str(ev["chord"]))

                if ev["stroke"] in ("down", "up"):
                    c.setFont("Helvetica-Bold", 9)
                    c.setFillColor(colors.HexColor("#047857"))
                    arrow = "v" if ev["stroke"] == "down" else "^"
                    c.drawString(ex - 2, top_str_y + 6, arrow)

                grp: List[TabNoteEvent] = ev["notes"]  # type: ignore[assignment]
                for n in grp:
                    sy = top_str_y - (n.string - 1) * string_gap
                    lbl = "X" if "dead_note" in n.techniques else str(n.fret)
                    if "bend" in n.techniques:
                        lbl += "b"
                    elif "vibrato" in n.techniques:
                        lbl += "~"
                    elif "hammer_on" in n.techniques:
                        lbl += "h"
                    elif "pull_off" in n.techniques:
                        lbl += "p"
                    elif "slide_up" in n.techniques:
                        lbl += "/"
                    elif "slide_down" in n.techniques:
                        lbl += "\\"

                    # Small white backing behind fret digit
                    c.setFillColor(colors.HexColor("#FEF3C7") if ev["is_inferred"] else colors.white)
                    c.rect(ex - 5, sy - 4, max(10, len(lbl) * 5.2), 9, fill=1, stroke=0)
                    c.setFont("Helvetica-Bold", 8.5)
                    c.setFillColor(colors.HexColor("#111827"))
                    c.drawCentredString(ex, sy - 3, lbl)

        y_cursor -= row_height

    c.save()
    return out_path


def export_midi(result: TranscriptionResult, out_path: Path) -> Path:
    """Export transcription to standard MIDI (.mid) with pitch bends."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pm = pretty_midi.PrettyMIDI(initial_tempo=max(40.0, float(result.bpm)))
    prog_map = {"acoustic": 25, "electric_clean": 27, "electric_high_gain": 30}
    inst = pretty_midi.Instrument(program=prog_map.get(result.guitar_type, 25), name="Guitar")

    for n in result.notes:
        vel = int(min(127, max(45, round(n.confidence * 115))))
        start = max(0.0, float(n.time_sec))
        end = max(start + 0.06, start + float(n.duration_sec))
        inst.notes.append(pretty_midi.Note(velocity=vel, pitch=int(n.midi_pitch), start=start, end=end))
        if "bend" in n.techniques or n.bend_semitones >= 0.5:
            bend_val = int(min(8191, round((max(0.5, n.bend_semitones) / 2.0) * 8191)))
            mid_t = start + (end - start) * 0.45
            inst.pitch_bends.append(pretty_midi.PitchBend(pitch=bend_val, time=mid_t))
            inst.pitch_bends.append(pretty_midi.PitchBend(pitch=0, time=end))

    pm.instruments.append(inst)
    pm.write(str(out_path))
    return out_path
