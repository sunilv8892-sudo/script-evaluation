from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image

from grading import EvaluationSummary, grade_script, parse_answer_key
from ocr import DEFAULT_TROCR_MODEL, FALLBACK_TROCR_MODEL, annotate_blocks, extract_text_blocks

APP_TITLE = "Handwritten Paper Evaluation"
APP_SUBTITLE = "Upload a photo of a handwritten answer sheet, extract the text, and compare it against your answer key."


st.set_page_config(page_title=APP_TITLE, page_icon="📝", layout="wide")


st.markdown(
    """
    <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(212, 175, 55, 0.12), transparent 24%),
                radial-gradient(circle at top right, rgba(255, 255, 255, 0.04), transparent 20%),
                linear-gradient(180deg, #100d0a 0%, #0c0a08 100%);
            color: #f5efe6;
        }
        h1, h2, h3, h4 {
            font-family: Georgia, "Times New Roman", serif;
            letter-spacing: 0.01em;
        }
        .hero {
            padding: 1.5rem 1.5rem 1.25rem 1.5rem;
            border: 1px solid rgba(212, 175, 55, 0.18);
            border-radius: 22px;
            background: linear-gradient(135deg, rgba(255, 255, 255, 0.04), rgba(212, 175, 55, 0.04));
            box-shadow: 0 14px 50px rgba(0, 0, 0, 0.28);
            margin-bottom: 1rem;
        }
        .metric-card {
            padding: 1rem 1rem 0.9rem 1rem;
            border-radius: 18px;
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.08);
        }
        .small-label {
            color: rgba(245, 239, 230, 0.72);
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.14em;
        }
        .score-value {
            font-size: 1.9rem;
            font-weight: 700;
            color: #f4d77a;
            font-family: Georgia, "Times New Roman", serif;
        }
        .text-block {
            padding: 0.9rem 1rem;
            border-radius: 16px;
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.08);
            margin-bottom: 0.75rem;
        }
        .text-block pre {
            white-space: pre-wrap;
            word-break: break-word;
            margin: 0;
            color: #f5efe6;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


st.markdown(
    f"""
    <div class="hero">
        <div class="small-label">Handwritten Evaluation System</div>
        <h1 style="margin: 0.25rem 0 0.4rem 0;">{APP_TITLE}</h1>
        <p style="margin: 0; max-width: 900px; color: rgba(245, 239, 230, 0.82);">
            {APP_SUBTITLE} The default OCR engine is TrOCR large handwritten, which is the strongest local model for handwriting recognition.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


def load_image(uploaded_file) -> Image.Image:
    image = Image.open(uploaded_file).convert("RGB")
    return image


with st.sidebar:
    st.header("Settings")
    model_choice = st.selectbox(
        "OCR model",
        [
            DEFAULT_TROCR_MODEL,
            FALLBACK_TROCR_MODEL,
        ],
        index=0,
        help="The large handwritten model gives the best accuracy. The base model is faster on CPU.",
    )
    batch_size = st.slider("OCR batch size", min_value=1, max_value=8, value=4)
    show_annotations = st.checkbox("Show annotated page", value=True)
    st.caption("Best results: clear lighting, flat page, visible question numbers, and one answer block per question.")

uploaded_file = st.file_uploader(
    "Upload a handwritten answer sheet photo",
    type=["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"],
)

answer_key_text = st.text_area(
    "Answer key",
    height=260,
    placeholder="Paste JSON or plain text blocks here. Example: [{\"question\": \"1\", \"answer\": \"...\", \"marks\": 5}]",
)

run_clicked = st.button("Run evaluation", type="primary")

if uploaded_file and run_clicked:
    try:
        image = load_image(uploaded_file)
    except Exception as exc:  # pragma: no cover - user-facing failure
        st.error(f"Could not open the uploaded image: {exc}")
        st.stop()

    answer_items = []
    if answer_key_text.strip():
        try:
            answer_items = parse_answer_key(answer_key_text)
        except Exception as exc:
            st.error(f"Could not parse the answer key: {exc}")
            st.stop()

    with st.spinner("Running handwriting OCR. The first run may download the selected model from Hugging Face."):
        try:
            blocks = extract_text_blocks(image, model_name=model_choice, batch_size=batch_size)
            summary: EvaluationSummary = grade_script(answer_items, blocks) if answer_items else EvaluationSummary(results=[], total_awarded=0.0, total_max=0.0, ungraded_blocks=[block.index for block in blocks])
            annotated_image = annotate_blocks(image, blocks) if show_annotations else None
        except Exception as exc:  # pragma: no cover - user-facing failure
            st.error(
                "OCR failed. If the large model is too heavy for your machine, switch to the base model in the sidebar and try again.\n\n"
                f"Details: {exc}"
            )
            st.stop()

    total_blocks = len(blocks)
    total_questions = len(answer_items)
    total_awarded = summary.total_awarded
    total_max = summary.total_max if summary.total_max else sum(item.marks for item in answer_items)
    overall_percent = (total_awarded / total_max * 100.0) if total_max else 0.0

    metric_columns = st.columns(4)
    metric_columns[0].markdown(
        f'<div class="metric-card"><div class="small-label">Detected blocks</div><div class="score-value">{total_blocks}</div></div>',
        unsafe_allow_html=True,
    )
    metric_columns[1].markdown(
        f'<div class="metric-card"><div class="small-label">Questions graded</div><div class="score-value">{total_questions}</div></div>',
        unsafe_allow_html=True,
    )
    metric_columns[2].markdown(
        f'<div class="metric-card"><div class="small-label">Score</div><div class="score-value">{total_awarded:.2f}/{total_max:.2f}</div></div>',
        unsafe_allow_html=True,
    )
    metric_columns[3].markdown(
        f'<div class="metric-card"><div class="small-label">Percent</div><div class="score-value">{overall_percent:.1f}%</div></div>',
        unsafe_allow_html=True,
    )

    if show_annotations and annotated_image is not None:
        st.subheader("Annotated page")
        st.image(annotated_image, use_container_width=True)

    st.subheader("OCR output")
    if blocks:
        for block in blocks:
            title = f"Block {block.index + 1}"
            if block.question_label:
                title += f"  |  Question {block.question_label}"
            with st.expander(title, expanded=block.index == 0):
                st.markdown(
                    f"<div class='text-block'><div class='small-label'>Recognized text</div><pre>{block.text or block.raw_text or '[blank]'}</pre></div>",
                    unsafe_allow_html=True,
                )
                st.caption(f"Bounding box: {block.bbox} | Lines merged: {block.line_count}")
    else:
        st.info("No text blocks were detected. Try a clearer image or a tighter crop.")

    if answer_items:
        st.subheader("Grading results")
        rows = []
        for result in summary.results:
            rows.append(
                {
                    "Question": result.question,
                    "Matched block": result.matched_block_index + 1 if result.matched_block_index is not None else None,
                    "Mode": result.match_mode,
                    "Similarity": round(result.similarity * 100.0, 1),
                    "Marks awarded": result.awarded_marks,
                    "Max marks": result.max_marks,
                    "Matched keywords": ", ".join(result.matched_keywords[:8]),
                    "Missing keywords": ", ".join(result.missing_keywords[:8]),
                    "Notes": result.notes,
                }
            )
        st.table(rows)

        export = {
            "summary": {
                "total_awarded": summary.total_awarded,
                "total_max": summary.total_max,
                "percent": overall_percent,
                "ungraded_blocks": summary.ungraded_blocks,
            },
            "results": [
                {
                    "question": result.question,
                    "expected_answer": result.expected_answer,
                    "recognized_answer": result.recognized_answer,
                    "similarity": result.similarity,
                    "max_marks": result.max_marks,
                    "awarded_marks": result.awarded_marks,
                    "matched_keywords": result.matched_keywords,
                    "missing_keywords": result.missing_keywords,
                    "matched_block_index": result.matched_block_index,
                    "match_mode": result.match_mode,
                    "notes": result.notes,
                }
                for result in summary.results
            ],
        }
        st.download_button(
            "Download results JSON",
            data=json.dumps(export, indent=2),
            file_name="paper-evaluation-results.json",
            mime="application/json",
        )

    if summary.ungraded_blocks:
        st.caption(f"Unmatched OCR blocks: {', '.join(str(index + 1) for index in summary.ungraded_blocks)}")

elif run_clicked and not uploaded_file:
    st.warning("Upload a handwritten answer sheet image before running evaluation.")

st.markdown(
    """
    <div style="margin-top: 2rem; color: rgba(245, 239, 230, 0.72); font-size: 0.92rem;">
        Note: this system works best when the handwritten answers are reasonably legible and question numbers are visible. If the large OCR model is too slow on your machine, switch to the base handwritten model in the sidebar.
    </div>
    """,
    unsafe_allow_html=True,
)
