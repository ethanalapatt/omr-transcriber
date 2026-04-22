"""
Build a music21 Score from RhythmNote list and export to MusicXML and ABC notation.
"""

from pathlib import Path
from postprocessing.rhythm import RhythmNote

DURATION_QUARTER_LENGTH = {
    "whole":   4.0,
    "half":    2.0,
    "quarter": 1.0,
    "eighth":  0.5,
    "16th":    0.25,
    "32nd":    0.125,
}


def build_score(rhythm_notes: list[RhythmNote], time_sig: str = "4/4", title: str = "OMR Output"):
    """Build a music21 Score from transcribed notes."""
    from music21 import stream, note, meter, metadata, tempo

    score = stream.Score()
    score.metadata = metadata.Metadata()
    score.metadata.title = title

    part = stream.Part()
    part.append(meter.TimeSignature(time_sig))
    part.append(tempo.MetronomeMark(number=120))

    measure = stream.Measure(number=1)
    measure_beats = 0.0
    beats_per_measure = int(time_sig.split("/")[0])

    for rn in rhythm_notes:
        ql = DURATION_QUARTER_LENGTH.get(rn.duration_type, 1.0)
        if rn.is_dotted:
            ql *= 1.5

        if rn.note.midi_note > 0:
            n = note.Note()
            n.pitch.midi = rn.note.midi_note
            n.duration.quarterLength = ql
        else:
            n = note.Rest()
            n.duration.quarterLength = ql

        # Fill current measure or start a new one
        if measure_beats + ql > beats_per_measure:
            # Pad incomplete measure with rest
            remaining = beats_per_measure - measure_beats
            if remaining > 0:
                rest = note.Rest()
                rest.duration.quarterLength = remaining
                measure.append(rest)
            part.append(measure)
            measure = stream.Measure(number=len(list(part.getElementsByClass(stream.Measure))) + 1)
            measure_beats = 0.0

        measure.append(n)
        measure_beats += ql

    if measure_beats > 0:
        part.append(measure)

    score.append(part)
    return score


def export_musicxml(rhythm_notes: list[RhythmNote], output_path: str | Path, **kwargs) -> Path:
    output_path = Path(output_path)
    score = build_score(rhythm_notes, **kwargs)
    score.write("musicxml", fp=str(output_path))
    print(f"[exporter] MusicXML written to {output_path}")
    return output_path


def export_abc(rhythm_notes: list[RhythmNote], output_path: str | Path, title: str = "OMR Output") -> Path:
    output_path = Path(output_path)

    ABC_DURATIONS = {
        "whole": "8", "half": "4", "quarter": "2", "eighth": "1",
        "16th": "/2", "32nd": "/4",
    }

    lines = [
        "X:1",
        f"T:{title}",
        "M:4/4",
        "L:1/8",
        "Q:120",
        "K:C",
    ]

    abc_notes = []
    for rn in rhythm_notes:
        if rn.note.midi_note <= 0:
            abc_notes.append("z")
            continue

        pitch = rn.note.pitch_name  # e.g. "C4", "G#5"
        letter = pitch[0]
        octave_num = int(pitch[-1])

        # ABC notation: C4=C, C5=c, C6=c', C3=C,
        if octave_num <= 4:
            abc_letter = letter.upper()
            commas = "," * max(0, 4 - octave_num)
            abc_pitch = abc_letter + commas
        else:
            abc_letter = letter.lower()
            primes = "'" * (octave_num - 5)
            abc_pitch = abc_letter + primes

        dur_str = ABC_DURATIONS.get(rn.duration_type, "2")
        if rn.is_dotted:
            dur_str = dur_str + "3" if dur_str.isdigit() else dur_str

        abc_notes.append(abc_pitch + dur_str)

    lines.append(" ".join(abc_notes))
    output_path.write_text("\n".join(lines))
    print(f"[exporter] ABC notation written to {output_path}")
    return output_path
