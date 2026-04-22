# Handwritten Music Score Transcription (OMR)

Upload a photo of handwritten sheet music → detects noteheads, clefs, beams, rests → outputs MusicXML or ABC notation.

## Setup

```bash
pip install -r requirements.txt
```

## Run the Gradio Demo

```bash
python app/gradio_app.py
```

Opens at `http://localhost:7860`

## Fine-tune on CVC-MUSCIMA (for real accuracy)

```bash
# 1. Download MUSCIMA++ from https://ufal.mff.cuni.cz/muscima
#    Extract to data/muscima_pp/

# 2. Prepare YOLO dataset
python scripts/prepare_muscima.py

# 3. Fine-tune YOLOv8
python scripts/train.py --epochs 50 --model yolov8s --batch 16
```

---

## Architecture

```
Image Input
  └─ preprocessing/deskew.py        Hough-based skew correction
  └─ preprocessing/binarize.py      CLAHE + adaptive / Otsu / Sauvola threshold
  └─ preprocessing/staff_lines.py   Horizontal run-length staff detection + morphological removal

Detection
  └─ detection/model.py             YOLOv8 wrapper (ultralytics), 24 music symbol classes
  └─ detection/dataset.py           CVC-MUSCIMA → YOLO label converter

Post-processing
  └─ postprocessing/pitch.py        Staff-relative y-position → pitch name + MIDI number
  └─ postprocessing/rhythm.py       Beam/flag/stem proximity → duration inference

Notation Export
  └─ notation/exporter.py           music21 Score → MusicXML / ABC notation

Visualization
  └─ visualization/overlay.py       Bounding box overlay, before/after comparison

UI
  └─ app/gradio_app.py              Gradio demo — upload → detect → download
```

## Why YOLOv8 over R-CNN?

| | YOLOv8 | Faster R-CNN |
|---|---|---|
| Speed | ~50ms/image | ~200ms/image |
| Overlapping symbols | NMS handles well | Anchors struggle |
| Small objects (dots, accidentals) | Strong with small anchor grid | Requires careful anchor tuning |
| Training data needs | Lower | Higher |
| Deployment | Single `.pt` file | More complex graph |

Handwritten music is particularly suited to YOLO because symbols vary wildly in scale (whole note vs. augmentation dot), density (chords), and overlap (beams crossing noteheads).

## Staff Line Removal

Implemented in `preprocessing/staff_lines.py` without external libraries:

1. **Detection**: horizontal run-length analysis — rows with >40% black pixels are staff line candidates
2. **Grouping**: consecutive candidate rows merged into single line positions
3. **Removal**: morphological check — a pixel on a staff line row is erased only if it has <2 dark vertical neighbors, preserving notehead pixels that cross the line

## Pitch Assignment Formula

```
staff_position = (bottom_line_y - notehead_center_y) / (staff_space / 2)
```

Position 0 = bottom line (E4 in treble clef), each unit = one staff position (line or space). Ledger lines handled by extrapolation below/above the 5-line system.

## Detected Symbol Classes (24)

`notehead_filled`, `notehead_open`, `stem`, `beam`, `flag`, `rest_whole/half/quarter/eighth`,
`clef_treble/bass/alto`, `time_sig_num/den`, `key_sig_sharp/flat`, `bar_line`,
`ledger_line`, `slur`, `tie`, `dot`, `accidental_sharp/flat/natural`
