from __future__ import annotations

import re
import unicodedata


_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)?")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9'\- ]+")
_CENTURY_RE = re.compile(r"\b([0-9]{1,2})(?:e|eme|ème|eme)?\s*siecle\b")

INPUT_MODES = {
    "title_only",
    "abstract_only",
    "title_abstract",
    "title_subtitle_abstract",
    "fulltext_only",
    "title_subtitle_abstract_fulltext",
}

KEYWORD_VARIANTS = {
    "amerindien": "indien amerique",
    "amerindiens": "indien amerique",
    "amerindienne": "indien amerique",
    "amerindiennes": "indien amerique",
    "indien d'amerique": "indien amerique",
    "indiens d'amerique": "indien amerique",
    "indien d amerique": "indien amerique",
    "indiens d amerique": "indien amerique",
    "xixe siecle": "19 siecle",
    "xxe siecle": "20 siecle",
    "xxie siecle": "21 siecle",
}

REDUCIBLE_KEYWORD_TOKENS = {
    "fr": {"d", "de", "des", "du", "l", "la", "le", "les", "et"},
    "en": {"a", "an", "and", "of", "the"},
    "es": {"de", "del", "el", "la", "las", "los", "y"},
    "pt": {"a", "as", "de", "do", "dos", "e", "o", "os"},
}


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.lower().strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.replace("’", "'")
    text = text.replace("–", "-").replace("—", "-")
    text = _CENTURY_RE.sub(lambda match: f"{match.group(1)} siecle", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def _singularize_token(token: str, language: str | None = None) -> str:
    if len(token) <= 3:
        return token

    if language == "fr":
        if token.endswith("aux") and len(token) > 4:
            return token[:-3] + "al"
        if token.endswith("eaux") and len(token) > 5:
            return token
        if token.endswith("s") and not token.endswith(("us", "is")):
            return token[:-1]
        return token

    if language in {"en", "es", "pt"}:
        if token.endswith("ies") and len(token) > 4:
            return token[:-3] + "y"
        if token.endswith("es") and len(token) > 4:
            return token[:-2]
        if token.endswith("s") and len(token) > 3:
            return token[:-1]
        return token

    if token.endswith("s") and len(token) > 4:
        return token[:-1]
    return token


def _normalize_keyword_base(keyword: str) -> str:
    text = normalize_text(keyword)
    text = _NON_ALNUM_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def normalize_keyword(keyword: str, *, aggressive: bool = False, language: str | None = None) -> str:
    text = _normalize_keyword_base(keyword)
    if not text:
        return ""

    if not aggressive:
        return text

    text = KEYWORD_VARIANTS.get(text, text)
    tokens = _TOKEN_RE.findall(text)
    reduced_tokens = []
    reducible = REDUCIBLE_KEYWORD_TOKENS.get(language or "", set())

    for token in tokens:
        if token in reducible:
            continue
        reduced_tokens.append(_singularize_token(token, language))

    normalized = " ".join(token for token in reduced_tokens if token)
    normalized = KEYWORD_VARIANTS.get(normalized, normalized)
    return normalized.strip()


def select_abstract(article: dict) -> str:
    abstract = article.get("abstract")
    if isinstance(abstract, str) and abstract.strip():
        return abstract.strip()

    abstracts = article.get("abstracts")
    if not isinstance(abstracts, dict):
        return ""

    preferred_languages = []
    article_lang = article.get("lang")
    if article_lang:
        preferred_languages.append(str(article_lang).lower())
    preferred_languages.extend(["fr", "en", "es", "pt"])

    seen = set()
    for language in preferred_languages:
        if language in seen:
            continue
        seen.add(language)
        value = abstracts.get(language)
        if isinstance(value, str) and value.strip():
            return value.strip()

    for value in abstracts.values():
        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


def select_fulltext(article: dict, *, max_paragraphs: int | None = None) -> str:
    paragraphs = article.get("fulltext_paragraphs")
    if isinstance(paragraphs, list) and max_paragraphs is not None:
        selected = [paragraph.strip() for paragraph in paragraphs if isinstance(paragraph, str) and paragraph.strip()]
        selected = selected[:max_paragraphs]
        return "\n\n".join(selected).strip()

    fulltext = article.get("fulltext")
    if isinstance(fulltext, str) and fulltext.strip():
        return fulltext.strip()

    if isinstance(paragraphs, list):
        selected = [paragraph.strip() for paragraph in paragraphs if isinstance(paragraph, str) and paragraph.strip()]
        return "\n\n".join(selected).strip()

    return ""


def build_input_text(
    article: dict,
    *,
    mode: str = "title_subtitle_abstract",
    max_fulltext_paragraphs: int | None = 8,
) -> str:
    if mode not in INPUT_MODES:
        raise ValueError(f"Unknown input mode: {mode}")

    title = article.get("title", "")
    subtitle = article.get("subtitle", "")
    abstract = select_abstract(article)
    fulltext = select_fulltext(article, max_paragraphs=max_fulltext_paragraphs)

    if mode == "title_only":
        parts = [title]
    elif mode == "abstract_only":
        parts = [abstract]
    elif mode == "title_abstract":
        parts = [title, abstract]
    elif mode == "title_subtitle_abstract":
        parts = [title, subtitle, abstract]
    elif mode == "fulltext_only":
        parts = [fulltext]
    elif mode == "title_subtitle_abstract_fulltext":
        parts = [title, subtitle, abstract, fulltext]
    else:
        parts = [title, subtitle, abstract]

    cleaned_parts = []
    for part in parts:
        if isinstance(part, str):
            value = part.strip()
            if value:
                cleaned_parts.append(value)
    return " ".join(cleaned_parts)


def tokenize_text(text: str, *, aggressive: bool = False, language: str | None = None) -> list[str]:
    normalized = normalize_keyword(text, aggressive=aggressive, language=language)
    return _TOKEN_RE.findall(normalized)
