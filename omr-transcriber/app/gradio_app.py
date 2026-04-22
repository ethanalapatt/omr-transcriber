import sys
import tempfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from preprocessing import deskew, binarize, detect_staff_lines, remove_staff_lines
from detection import OMRDetector
from postprocessing import assign_pitches, infer_durations
from notation import export_musicxml, export_abc
from visualization import draw_detections, draw_staff_lines, side_by_side

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

detector = OMRDetector(conf_threshold=0.35)


def run_omr(
    image_path: str,
    conf_threshold: float,
    binarize_method: str,
    output_format: str,
    show_staff_lines: bool,
):
    if image_path is None:
        return None, None, "Upload an image to begin.", None

    image = cv2.imread(image_path)
    if image is None:
        return None, None, "Could not read image.", None

    # --- Preprocessing ---
    deskewed = deskew(image)
    binary = binarize(deskewed, method=binarize_method)
    systems = detect_staff_lines(binary)
    cleaned = remove_staff_lines(binary, systems)

    # --- Detection ---
    detector.conf_threshold = conf_threshold
    detections = detector.predict(deskewed)

    # --- Postprocessing ---
    notes = assign_pitches(detections, systems)
    rhythm_notes = infer_durations(notes, detections)

    # --- Visualization ---
    annotated = draw_detections(deskewed, detections)
    if show_staff_lines:
        annotated = draw_staff_lines(annotated, systems)

    comparison = side_by_side(image, annotated, "Original", "Detected")
    comparison_rgb = cv2.cvtColor(comparison, cv2.COLOR_BGR2RGB)

    binary_rgb = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)

    # --- Export ---
    with tempfile.NamedTemporaryFile(
        suffix=".xml" if output_format == "MusicXML" else ".abc",
        delete=False,
        dir=RESULTS_DIR,
    ) as f:
        out_path = Path(f.name)

    if output_format == "MusicXML":
        export_musicxml(rhythm_notes, out_path, title="OMR Result")
    else:
        export_abc(rhythm_notes, out_path, title="OMR Result")

    # --- Summary ---
    n_clusters = len(set(d["class_name"] for d in detections))
    noteheads = [d for d in detections if "notehead" in d["class_name"]]
    pitched = [n for n in notes if n.midi_note > 0]
    pitch_list = ", ".join(n.pitch_name for n in pitched[:12])
    if len(pitched) > 12:
        pitch_list += f" ... (+{len(pitched)-12} more)"

    summary = (
        f"**Staff systems detected:** {len(systems)}\n\n"
        f"**Total detections:** {len(detections)} objects across {n_clusters} classes\n\n"
        f"**Noteheads:** {len(noteheads)}\n\n"
        f"**Pitches assigned:** {len(pitched)}\n\n"
        f"**Pitch sequence:** {pitch_list or 'none (upload a score with noteheads)'}\n\n"
        f"**Output format:** {output_format}"
    )

    return comparison_rgb, binary_rgb, summary, str(out_path)


with gr.Blocks(theme=gr.themes.Base(), title="OMR Transcriber") as demo:
    gr.Markdown(
        "# Handwritten Music Score Transcriber\n"
        "Upload a photo of handwritten sheet music to detect symbols and export notation."
    )

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="filepath", label="Sheet Music Image")

            with gr.Accordion("Settings", open=True):
                conf_slider = gr.Slider(0.1, 0.9, value=0.35, step=0.05, label="Detection Confidence Threshold")
                binarize_sel = gr.Radio(["adaptive", "otsu", "sauvola"], value="adaptive", label="Binarization Method")
                output_fmt = gr.Radio(["MusicXML", "ABC"], value="MusicXML", label="Export Format")
                show_staff_cb = gr.Checkbox(value=True, label="Overlay Staff Lines")

            run_btn = gr.Button("Transcribe", variant="primary")

        with gr.Column(scale=2):
            comparison_out = gr.Image(label="Original vs Detected")
            binary_out = gr.Image(label="Preprocessed (Binary)")
            summary_out = gr.Markdown()
            download_out = gr.File(label="Download Notation File")

    run_btn.click(
        run_omr,
        inputs=[image_input, conf_slider, binarize_sel, output_fmt, show_staff_cb],
        outputs=[comparison_out, binary_out, summary_out, download_out],
    )

    gr.Markdown(
        "---\n"
        "**Note:** Fine-tune the detector on CVC-MUSCIMA for best results.\n"
        "See `scripts/prepare_muscima.py` and `scripts/train.py`."
    )

if __name__ == "__main__":
    demo.launch(share=False, server_port=7860)
