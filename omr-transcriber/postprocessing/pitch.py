"""
Assign pitch names and MIDI numbers to detected noteheads based on
their vertical position relative to detected staff lines.
"""

from dataclasses import dataclass
from preprocessing.staff_lines import StaffSystem

# Diatonic pitch steps for treble clef (bottom line = E4, each step = half space)
# Position index 0 = bottom line (E4), index increases upward
TREBLE_CLEF_PITCHES = [
    # Below staff (ledger lines down)
    ("C4", 60), ("D4", 62),
    # Staff lines and spaces (bottom to top)
    ("E4", 64), ("F4", 65), ("G4", 67), ("A4", 69), ("B4", 71),
    ("C5", 72), ("D5", 74), ("E5", 76), ("F5", 77), ("G5", 79),
    ("A5", 81), ("B5", 83),
    # Above staff
    ("C6", 84), ("D6", 86), ("E6", 88),
]

BASS_CLEF_PITCHES = [
    ("E2", 40), ("F2", 41), ("G2", 43), ("A2", 45), ("B2", 47),
    ("C3", 48), ("D3", 50), ("E3", 52), ("F3", 53), ("G3", 55),
    ("A3", 57), ("B3", 59), ("C4", 60), ("D4", 62),
    ("E4", 64), ("F4", 65), ("G4", 67),
]


@dataclass
class NoteDetection:
    class_name: str
    confidence: float
    bbox: list[float]       # [x1, y1, x2, y2]
    pitch_name: str = ""
    midi_note: int = -1
    staff_position: float = 0.0  # 0 = bottom line, 1 = first space, etc.
    clef: str = "treble"


def _center_y(bbox: list[float]) -> float:
    return (bbox[1] + bbox[3]) / 2


def _assign_pitch_treble(staff_pos: float) -> tuple[str, int]:
    """staff_pos = 0 at bottom line, increases by 0.5 per half-step (line/space)."""
    idx = round(staff_pos * 2) + 4  # offset to align with TREBLE_CLEF_PITCHES
    idx = max(0, min(idx, len(TREBLE_CLEF_PITCHES) - 1))
    return TREBLE_CLEF_PITCHES[idx]


def _assign_pitch_bass(staff_pos: float) -> tuple[str, int]:
    idx = round(staff_pos * 2) + 4
    idx = max(0, min(idx, len(BASS_CLEF_PITCHES) - 1))
    return BASS_CLEF_PITCHES[idx]


def assign_pitches(
    detections: list[dict],
    systems: list[StaffSystem],
    clef_map: dict[int, str] | None = None,
) -> list[NoteDetection]:
    """
    For each notehead detection, find the nearest staff system and compute
    the staff-relative position, then map to pitch name + MIDI number.

    clef_map: {system_index: 'treble'|'bass'|'alto'} — defaults to treble
    """
    clef_map = clef_map or {}
    notes: list[NoteDetection] = []

    for det in detections:
        if det["class_name"] not in ("notehead_filled", "notehead_open"):
            continue

        note = NoteDetection(
            class_name=det["class_name"],
            confidence=det["confidence"],
            bbox=det["bbox"],
        )

        cy = _center_y(det["bbox"])

        if not systems:
            notes.append(note)
            continue

        # Find nearest staff system
        nearest_sys = min(systems, key=lambda s: abs(cy - (s.top + s.bottom) / 2))
        sys_idx = systems.index(nearest_sys)
        clef = clef_map.get(sys_idx, "treble")
        note.clef = clef

        # staff_position: 0 = bottom line, 4 = top line, fractions = spaces
        space = nearest_sys.staff_space
        bottom_line_y = nearest_sys.line_y_positions[-1]  # largest y = bottom visually
        # Invert: higher on image (smaller y) = higher pitch
        staff_pos = (bottom_line_y - cy) / (space / 2)
        note.staff_position = staff_pos

        if clef == "bass":
            note.pitch_name, note.midi_note = _assign_pitch_bass(staff_pos)
        else:
            note.pitch_name, note.midi_note = _assign_pitch_treble(staff_pos)

        notes.append(note)

    return notes
