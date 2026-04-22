"""
Infer note durations from spatial relationships between noteheads, stems, beams, and flags.
"""

from dataclasses import dataclass, field
from postprocessing.pitch import NoteDetection

DURATION_NAMES = {
    4.0: "whole",
    2.0: "half",
    1.0: "quarter",
    0.5: "eighth",
    0.25: "16th",
    0.125: "32nd",
}


@dataclass
class RhythmNote:
    note: NoteDetection
    duration_type: str = "quarter"
    duration_beats: float = 1.0
    is_dotted: bool = False
    beam_group: int = -1


def _iou_x(b1: list[float], b2: list[float]) -> float:
    """Horizontal overlap ratio between two bboxes."""
    x1 = max(b1[0], b2[0])
    x2 = min(b1[2], b2[2])
    overlap = max(0.0, x2 - x1)
    union = max(b1[2], b2[2]) - min(b1[0], b2[0])
    return overlap / union if union > 0 else 0.0


def _nearby_y(b1: list[float], b2: list[float], threshold: float = 80.0) -> bool:
    c1 = (b1[1] + b1[3]) / 2
    c2 = (b2[1] + b2[3]) / 2
    return abs(c1 - c2) < threshold


def _bbox_center_x(bbox: list[float]) -> float:
    return (bbox[0] + bbox[2]) / 2


def infer_durations(
    notes: list[NoteDetection],
    all_detections: list[dict],
) -> list[RhythmNote]:
    """
    Heuristic duration inference:
    - open notehead  + no beam/flag → half note
    - open notehead  + no stem      → whole note
    - filled notehead + beam        → eighth (or shorter depending on beam count)
    - filled notehead + flag        → eighth
    - filled notehead alone         → quarter
    - augmentation dot → multiply duration by 1.5
    """
    beams = [d for d in all_detections if d["class_name"] == "beam"]
    flags = [d for d in all_detections if d["class_name"] == "flag"]
    stems = [d for d in all_detections if d["class_name"] == "stem"]
    dots  = [d for d in all_detections if d["class_name"] == "dot"]

    rhythm_notes: list[RhythmNote] = []
    beam_group_counter = 0

    for note in notes:
        rn = RhythmNote(note=note)
        nb = note.bbox

        has_stem = any(_iou_x(nb, s["bbox"]) > 0.2 and _nearby_y(nb, s["bbox"], 100) for s in stems)
        has_beam = any(_iou_x(nb, b["bbox"]) > 0.1 and _nearby_y(nb, b["bbox"], 120) for b in beams)
        has_flag = any(_iou_x(nb, f["bbox"]) > 0.2 and _nearby_y(nb, f["bbox"], 100) for f in flags)
        has_dot  = any(_iou_x(nb, d["bbox"]) > 0.0 and _nearby_y(nb, d["bbox"], 30)  for d in dots)

        if note.class_name == "notehead_open":
            if has_stem:
                rn.duration_type = "half"
                rn.duration_beats = 2.0
            else:
                rn.duration_type = "whole"
                rn.duration_beats = 4.0

        elif note.class_name == "notehead_filled":
            if has_beam:
                # Count how many beams are attached — each doubles subdivision
                attached_beams = [
                    b for b in beams
                    if _iou_x(nb, b["bbox"]) > 0.1 and _nearby_y(nb, b["bbox"], 120)
                ]
                beam_count = min(len(attached_beams), 3)
                rn.duration_beats = 0.5 / (2 ** (beam_count - 1))
                rn.duration_type = DURATION_NAMES.get(rn.duration_beats, "32nd")
                rn.beam_group = beam_group_counter
            elif has_flag:
                rn.duration_type = "eighth"
                rn.duration_beats = 0.5
            else:
                rn.duration_type = "quarter"
                rn.duration_beats = 1.0

        if has_dot:
            rn.is_dotted = True
            rn.duration_beats *= 1.5

        rhythm_notes.append(rn)

    # Increment beam group at bar lines (crude heuristic: large x gap)
    rhythm_notes.sort(key=lambda r: _bbox_center_x(r.note.bbox))
    for i in range(1, len(rhythm_notes)):
        gap = rhythm_notes[i].note.bbox[0] - rhythm_notes[i - 1].note.bbox[2]
        if gap > 100 and rhythm_notes[i].beam_group == rhythm_notes[i - 1].beam_group:
            beam_group_counter += 1
            rhythm_notes[i].beam_group = beam_group_counter

    return rhythm_notes
