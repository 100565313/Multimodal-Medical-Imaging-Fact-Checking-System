"""
translation.py — Language detection and translation utilities for multilingual RAG.

This module keeps the corpus/index in English and only translates:
1. The user claim into English before retrieval.
2. The final textual answer back into the user's language if needed.

Supported initial setup:
- English
- Spanish

Models:
- Helsinki-NLP/opus-mt-es-en
- Helsinki-NLP/opus-mt-en-es
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from langdetect import DetectorFactory, LangDetectException, detect
from transformers import MarianMTModel, MarianTokenizer


# Make langdetect deterministic
DetectorFactory.seed = 0


SUPPORTED_LANGUAGES = {"en", "es"}

TRANSLATION_MODELS = {
    ("es", "en"): "Helsinki-NLP/opus-mt-es-en",
    ("en", "es"): "Helsinki-NLP/opus-mt-en-es",
}


@dataclass
class TranslationInfo:
    original_text: str
    translated_text: str
    source_language: str
    target_language: str
    was_translated: bool


def normalize_language_code(lang: str) -> str:
    """
    Normalize detected language codes.

    langdetect may return regional or unexpected variants.
    For now we only officially support English and Spanish.
    """
    if not lang:
        return "en"

    lang = lang.lower().strip()

    if lang.startswith("en"):
        return "en"

    if lang.startswith("es"):
        return "es"

    return lang


def detect_language(text: str) -> str:
    """
    Detect the language of a user claim.

    Defaults to English when the text is short, ambiguous, or contains
    typical English medical imaging terms.
    """
    text = (text or "").strip()
    text_lower = text.lower()

    if not text:
        return "en"

    english_markers = [
        "ct", "mri", "pet", "spect",
        "scan", "scans", "x-ray", "x ray", "xray",
        "ultrasound", "mammography", "fluoroscopy",
        "radiation", "ionizing", "magnetic", "tracer", "tracers",
    ]

    spanish_markers = [
        "tomografía", "tomografia", "resonancia", "magnética", "magnetica",
        "ecografía", "ecografia", "rayos", "radiación", "radiacion",
        "ionizante", "mamografía", "mamografia", "trazador", "trazadores",
    ]

    if any(marker in text_lower for marker in spanish_markers):
        return "es"

    if any(marker in text_lower for marker in english_markers):
        return "en"

    if len(text.split()) < 4:
        return "en"

    try:
        lang = detect(text)
        lang = normalize_language_code(lang)

        if lang not in SUPPORTED_LANGUAGES:
            return "en"

        return lang

    except LangDetectException:
        return "en"

@lru_cache(maxsize=4)
def load_translation_model(source_lang: str, target_lang: str):
    """
    Load and cache a MarianMT translation model.
    """
    key = (source_lang, target_lang)

    if key not in TRANSLATION_MODELS:
        raise ValueError(
            f"Unsupported translation direction: {source_lang} -> {target_lang}. "
            f"Supported directions: {list(TRANSLATION_MODELS.keys())}"
        )

    model_name = TRANSLATION_MODELS[key]

    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name)

    return tokenizer, model


def split_text_for_translation(text: str, max_chars: int = 900) -> list[str]:
    """
    Split long text into smaller chunks to avoid translation model truncation.

    This is simple and robust enough for explanations/evidence snippets.
    """
    text = (text or "").strip()

    if not text:
        return []

    if len(text) <= max_chars:
        return [text]

    pieces = []
    current = []

    sentences = text.replace("\n", " ").split(". ")

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        if not sentence.endswith("."):
            sentence += "."

        candidate = " ".join(current + [sentence]).strip()

        if len(candidate) > max_chars and current:
            pieces.append(" ".join(current).strip())
            current = [sentence]
        else:
            current.append(sentence)

    if current:
        pieces.append(" ".join(current).strip())

    return pieces


def translate_text(
    text: str,
    source_lang: str,
    target_lang: str,
    max_length: int = 512,
) -> str:
    """
    Translate text from source_lang to target_lang.

    If source and target are the same, returns the original text unchanged.
    """
    text = (text or "").strip()

    if not text:
        return ""

    source_lang = normalize_language_code(source_lang)
    target_lang = normalize_language_code(target_lang)

    if source_lang == target_lang:
        return text

    if source_lang not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported source language: {source_lang}. "
            f"Currently supported: {sorted(SUPPORTED_LANGUAGES)}"
        )

    if target_lang not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported target language: {target_lang}. "
            f"Currently supported: {sorted(SUPPORTED_LANGUAGES)}"
        )

    tokenizer, model = load_translation_model(source_lang, target_lang)

    translated_pieces = []

    for piece in split_text_for_translation(text):
        encoded = tokenizer(
            piece,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )

        generated = model.generate(
            **encoded,
            max_length=max_length,
            num_beams=4,
            early_stopping=True,
        )

        translated = tokenizer.decode(
            generated[0],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )

        translated_pieces.append(translated.strip())

    return " ".join(translated_pieces).strip()


def translate_claim_to_english(claim: str) -> TranslationInfo:
    """
    Detect claim language and translate it to English if needed.
    """
    original = (claim or "").strip()
    detected_lang = detect_language(original)

    if detected_lang == "en":
        return TranslationInfo(
            original_text=original,
            translated_text=original,
            source_language="en",
            target_language="en",
            was_translated=False,
        )

    if detected_lang not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Detected language '{detected_lang}' is not currently supported. "
            "Use English or Spanish."
        )

    translated = translate_text(
        text=original,
        source_lang=detected_lang,
        target_lang="en",
    )

    return TranslationInfo(
        original_text=original,
        translated_text=translated,
        source_language=detected_lang,
        target_language="en",
        was_translated=True,
    )


def translate_answer_from_english(
    text: str,
    target_language: str,
) -> str:
    """
    Translate an English answer field back to the user's language.
    """
    target_language = normalize_language_code(target_language)

    if target_language == "en":
        return text or ""

    if target_language not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported target language: {target_language}. "
            f"Currently supported: {sorted(SUPPORTED_LANGUAGES)}"
        )

    return translate_text(
        text=text or "",
        source_lang="en",
        target_lang=target_language,
    )


def translate_list_from_english(
    items: list[str],
    target_language: str,
) -> list[str]:
    """
    Translate a list of answer fields from English into the user's language.
    """
    if not items:
        return []

    target_language = normalize_language_code(target_language)

    if target_language == "en":
        return items

    return [
        translate_answer_from_english(item, target_language)
        for item in items
    ]


if __name__ == "__main__":
    test_claims = [
        "CT scans use ionizing radiation.",
        "La resonancia magnética no utiliza radiación ionizante.",
    ]

    for claim in test_claims:
        info = translate_claim_to_english(claim)
        print("-" * 70)
        print(f"Original:   {info.original_text}")
        print(f"Language:   {info.source_language}")
        print(f"Translated: {info.translated_text}")
        print(f"Changed:    {info.was_translated}")