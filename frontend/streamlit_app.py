"""Streamlit frontend with two windows/tabs.

Tab 1 - Chest X-Ray Analyzer:
    Upload -> shows the X-ray, pneumonia boxes, pneumothorax overlay, multi-label
    probabilities, severity level, confidence, uncertainty, and a safety warning.

Tab 2 - Agentic Embedding & Report Generator:
    Shows image/text embedding summaries, similar-case retrieval, the generated
    preliminary report, an evidence table, and JSON/TXT/PDF-style export buttons.

The frontend talks to the FastAPI backend over HTTP (``PPX_BACKEND_URL``). This
keeps the UI thin and lets backend and frontend scale independently in Docker.
"""

from __future__ import annotations

import io
import json
from typing import Any, Dict, Optional

import numpy as np
import requests
import streamlit as st

from config import settings

BACKEND = settings.backend_url
DISCLAIMER = (
    "RESEARCH PROTOTYPE - NOT A MEDICAL DEVICE. Preliminary automated outputs "
    "must be reviewed and confirmed by a qualified clinician / radiologist."
)

SEVERITY_COLORS = {
    "Low": "#2ecc71", "Moderate": "#f1c40f", "High": "#e67e22", "Critical": "#e74c3c",
}

st.set_page_config(page_title="Pneumonia / Pneumothorax AI", layout="wide")


# -- Helpers ------------------------------------------------------------------
def _backend_up() -> bool:
    try:
        r = requests.get(f"{BACKEND}/health", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def _post_file(endpoint: str, file_bytes: bytes, filename: str, data: Optional[Dict[str, Any]] = None):
    files = {"file": (filename, file_bytes)}
    r = requests.post(f"{BACKEND}{endpoint}", files=files, data=data or {}, timeout=300)
    r.raise_for_status()
    return r.json()


def _build_pdf(text: str) -> Optional[bytes]:
    """Best-effort PDF export; returns None if reportlab is unavailable."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas

        buffer = io.BytesIO()
        pdf = canvas.Canvas(buffer, pagesize=letter)
        width, height = letter
        y = height - 40
        for line in text.splitlines():
            pdf.drawString(40, y, line[:110])
            y -= 14
            if y < 40:
                pdf.showPage()
                y = height - 40
        pdf.save()
        return buffer.getvalue()
    except Exception:
        return None


def _draw_analysis(image_gray: np.ndarray, result: Dict[str, Any]) -> None:
    """Render detection boxes + pneumothorax overlay client-side."""
    from app.utils import viz

    rgb = viz._ensure_rgb(image_gray)
    det = result.get("detection", {})
    boxes = [d["box_xyxy"] for d in det.get("detections", [])]
    scores = [d["confidence"] for d in det.get("detections", [])]
    labels = [d["label"] for d in det.get("detections", [])]
    if boxes:
        rgb = viz.draw_boxes(rgb, boxes, labels=labels, scores=scores, color=(231, 76, 60))
    st.image(rgb, caption="Detected regions (red = candidate lung opacity)", use_column_width=True)


# -- Header -------------------------------------------------------------------
st.title("Chest X-Ray Pneumonia / Pneumothorax AI")
st.warning(DISCLAIMER)

if not _backend_up():
    st.error(
        f"Backend not reachable at {BACKEND}. Start it with "
        "`uvicorn app.main:app` or `docker compose up`."
    )

tab_analyzer, tab_report = st.tabs(
    ["Chest X-Ray Analyzer", "Agentic Embedding & Report Generator"]
)

# =============================================================================
# TAB 1: Chest X-Ray Analyzer
# =============================================================================
with tab_analyzer:
    st.subheader("Chest X-Ray Analyzer")
    up = st.file_uploader(
        "Upload a chest X-ray (DICOM / PNG / JPG / JPEG)",
        type=["dcm", "dicom", "png", "jpg", "jpeg"],
        key="analyzer_upload",
    )
    notes = st.text_area("Optional clinical notes (context only)", key="analyzer_notes")

    if up is not None and st.button("Analyze", key="analyze_btn"):
        file_bytes = up.read()
        with st.spinner("Running agentic analysis..."):
            try:
                result = _post_file("/inference", file_bytes, up.name, {"clinical_notes": notes})
            except Exception as exc:
                st.exception(exc)
                result = None

        if result:
            from app.utils import image_io

            try:
                gray = image_io.load_image_from_upload(up.name, file_bytes)
            except Exception:
                gray = None

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Uploaded X-ray + detections**")
                if gray is not None:
                    _draw_analysis(gray, result)
                else:
                    st.info("Could not render the image locally, but analysis succeeded.")

                ptx = result.get("pneumothorax", {})
                if ptx.get("present"):
                    st.markdown("**Pneumothorax (converted bounding boxes)**")
                    st.write(ptx.get("bounding_boxes", []))
                else:
                    st.caption("No pneumothorax region segmented.")

            with col2:
                sev = result.get("severity", {})
                sev_class = sev.get("severity_class", "Low")
                color = SEVERITY_COLORS.get(sev_class, "#95a5a6")
                st.markdown(
                    f"<h3 style='color:{color}'>Severity: {sev_class} "
                    f"({sev.get('severity_score_0_to_100', 0)}/100)</h3>",
                    unsafe_allow_html=True,
                )
                st.metric("Aggregate confidence", f"{result.get('confidence', 0):.2f}")
                st.metric("Uncertainty", f"{result.get('uncertainty', 0):.2f}")
                if sev.get("urgent_review_flag"):
                    st.error("URGENT REVIEW FLAG set (conservative safety default).")

                st.markdown("**Multi-label disease probabilities**")
                probs = result.get("classification", {}).get("probabilities", {})
                if probs:
                    st.bar_chart(probs)
                else:
                    st.caption("Classifier in placeholder mode; no probabilities.")

                if sev.get("reasons"):
                    st.markdown("**Severity reasons**")
                    for r in sev["reasons"]:
                        st.write("- " + r)
                if sev.get("uncertainty_flags"):
                    st.markdown("**Uncertainty flags**")
                    for f in sev["uncertainty_flags"]:
                        st.write("- " + f)

            st.info(result.get("safety_warning", DISCLAIMER))

# =============================================================================
# TAB 2: Agentic Embedding & Report Generator
# =============================================================================
with tab_report:
    st.subheader("Agentic Embedding & Report Generator")
    up2 = st.file_uploader(
        "Upload a chest X-ray for report generation",
        type=["dcm", "dicom", "png", "jpg", "jpeg"],
        key="report_upload",
    )
    notes2 = st.text_area("Optional clinical notes (context only)", key="report_notes")
    top_k = st.slider("Similar cases to retrieve (k)", 1, 10, 5, key="report_k")

    if up2 is not None and st.button("Generate embeddings + report", key="report_btn"):
        file_bytes2 = up2.read()

        with st.spinner("Computing embeddings..."):
            try:
                emb = _post_file(
                    "/embedding", file_bytes2, up2.name, {"text": notes2, "k": top_k}
                )
            except Exception as exc:
                st.exception(exc)
                emb = None

        if emb:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Image embedding summary**")
                st.json(emb.get("image_embedding", {}))
            with c2:
                st.markdown("**Text/report embedding summary**")
                st.json(emb.get("text_embedding", {}) or {"note": "no text provided"})

            st.markdown("**Similar case retrieval (context only)**")
            sims = emb.get("similar_cases", [])
            if sims:
                st.table(sims)
            else:
                st.caption("Vector store empty. Populate it with datasets/build_index.")

        with st.spinner("Generating grounded report..."):
            try:
                rep = _post_file(
                    "/report", file_bytes2, up2.name, {"clinical_notes": notes2, "k": top_k}
                )
            except Exception as exc:
                st.exception(exc)
                rep = None

        if rep:
            report = rep.get("report", {})
            validation = rep.get("validation", {})
            if not validation.get("valid", True):
                st.error("Report failed safety validation: " + str(validation.get("issues")))

            st.markdown("### Generated preliminary report")
            for sec in report.get("sections", []):
                st.markdown(f"**{sec['title']}**")
                st.write(sec["content"])

            st.markdown("### Evidence table")
            if report.get("evidence"):
                st.table(report["evidence"])

            # -- Export buttons ---------------------------------------------
            st.markdown("### Export")
            plain = report.get("plain_text", "")
            st.download_button(
                "Download JSON", data=json.dumps(rep, indent=2, default=str),
                file_name="preliminary_report.json", mime="application/json",
            )
            st.download_button(
                "Download TXT", data=plain,
                file_name="preliminary_report.txt", mime="text/plain",
            )
            pdf_bytes = _build_pdf(plain)
            if pdf_bytes is not None:
                st.download_button(
                    "Download PDF", data=pdf_bytes,
                    file_name="preliminary_report.pdf", mime="application/pdf",
                )
            st.info(rep.get("disclaimer", DISCLAIMER))
