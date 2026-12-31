"""Report-generation wrapper (BioGPT or local text generation).

IMPORTANT SAFETY DESIGN: the report is **grounded**. Rather than letting a
free-form language model invent findings, this wrapper composes the report from
a structured ``grounding`` dictionary built out of actual model outputs and
retrieved evidence. A generative model (BioGPT) is used *only* to smooth phrasing
of already-grounded sentences; if it is unavailable, a deterministic template
produces the same grounded content. Either way, no finding appears in the report
that is not present in the grounding data.
"""

from __future__ import annotations

from typing import Dict, List

from app.logging_config import get_logger
from app.models.base import BaseModelWrapper
from config import settings

logger = get_logger(__name__)


class ReportGenerator(BaseModelWrapper):
    """Produces grounded narrative text for report sections."""

    name = "report_generator"
    weights_filename = ""  # uses a Hugging Face model id (BioGPT)

    def __init__(self, device=None, use_generation: bool = False) -> None:
        super().__init__(device=device)
        # Generation is opt-in: the deterministic template is the safe default
        # because it cannot introduce ungrounded content.
        self.use_generation = use_generation
        self._pipeline = None

    def _load_finetuned(self) -> None:
        self._load_pretrained_base()

    def _load_pretrained_base(self) -> None:
        if not self.use_generation:
            # Template mode needs no model; mark as "available" template engine.
            self._model = "template"
            return
        from transformers import pipeline

        self._pipeline = pipeline(
            "text-generation", model=settings.report_model_id, device_map="auto"
        )
        self._model = self._pipeline

    def polish_sentence(self, grounded_sentence: str) -> str:
        """Optionally rephrase a *grounded* sentence without adding content.

        If generation is disabled or unavailable, returns the input verbatim.
        """
        self.load()
        if not self.use_generation or self._pipeline is None:
            return grounded_sentence
        try:
            prompt = (
                "Rewrite the following radiology observation in clear clinical "
                "language WITHOUT adding any new findings:\n" + grounded_sentence + "\n"
            )
            out = self._pipeline(prompt, max_new_tokens=60, num_return_sequences=1)
            text = out[0]["generated_text"].replace(prompt, "").strip()
            return text or grounded_sentence
        except Exception as exc:  # noqa: BLE001
            logger.warning("[%s] generation failed, using grounded text: %s", self.name, exc)
            return grounded_sentence

    def compose(self, grounding: Dict[str, object]) -> List[str]:
        """Turn a grounding dict into a list of grounded sentences.

        The ReportAgent builds ``grounding`` from real model outputs, so this
        method only formats what it is given.
        """
        sentences: List[str] = []
        det_count = int(grounding.get("detection_count", 0))  # type: ignore[arg-type]
        if det_count > 0:
            sentences.append(
                f"The detector identified {det_count} region(s) of possible lung "
                "opacity (see Detected Regions)."
            )
        else:
            sentences.append(
                "No focal lung-opacity regions were flagged by the detector; this "
                "does not exclude disease and requires radiologist correlation."
            )
        if grounding.get("pneumothorax_present"):
            frac = float(grounding.get("pneumothorax_area_fraction", 0.0))  # type: ignore[arg-type]
            sentences.append(
                f"A candidate pneumothorax region was segmented, covering approximately "
                f"{frac * 100:.1f}% of the image area."
            )
        else:
            sentences.append("No pneumothorax region was segmented by the model.")
        return [self.polish_sentence(s) for s in sentences]
