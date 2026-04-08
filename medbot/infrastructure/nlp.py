"""
Medical NLP — entity extraction powered by spaCy / scispaCy.
"""

from typing import List, Dict, Any

import spacy
import scispacy  # noqa: F401 — registers scispaCy pipelines

from medbot.core.config import settings


class MedicalNLP:
    """Wraps spaCy/scispaCy for medical entity extraction."""

    def __init__(self, model_name: str | None = None):
        model_name = model_name or settings.SPACY_MODEL
        try:
            print(f"Loading medical NLP model: {model_name} ...")
            self.nlp = spacy.load(model_name)
        except OSError as exc:
            print(
                f"Error loading spaCy model '{model_name}'. "
                "Ensure it is installed (pip install <model-url>)."
            )
            raise exc

    def extract_entities(self, text: str) -> List[Dict[str, Any]]:
        """Extract medical entities from text."""
        doc = self.nlp(text)
        entities = []
        for ent in doc.ents:
            entities.append(
                {
                    "text": ent.text,
                    "label": ent.label_,
                    "start": ent.start_char,
                    "end": ent.end_char,
                }
            )
        return entities
