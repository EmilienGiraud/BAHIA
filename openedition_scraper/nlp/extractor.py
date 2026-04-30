from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from typing import Iterable

from openedition_scraper.nlp.preprocess import normalize_text, tokenize_text


DEFAULT_KEYBERT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


STOPWORDS_BY_LANGUAGE = {
    "fr": {
        "a", "afin", "ainsi", "alors", "apres", "au", "aucun", "aucune", "aussi", "autre", "aux",
        "avec", "avoir", "car", "ce", "cela", "ces", "cet", "cette", "chez", "comme", "comment",
        "dans", "de", "des", "du", "elle", "en", "entre", "est", "et", "ete", "etre", "eu", "fait",
        "fois", "il", "ils", "je", "la", "le", "les", "leur", "leurs", "lors", "mais", "mes", "moi",
        "ne", "ni", "nos", "notre", "nous", "on", "ou", "par", "pas", "plus", "pour", "qu", "que",
        "qui", "sa", "sans", "se", "ses", "son", "sur", "tes", "toi", "tous", "tout", "tres", "tu",
        "un", "une", "vos", "votre", "vous", "d", "l", "c",
    },
    "en": {
        "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from", "has", "have", "in",
        "is", "it", "its", "of", "on", "or", "that", "the", "their", "this", "to", "was", "were",
        "with",
    },
    "es": {
        "a", "al", "como", "con", "de", "del", "el", "en", "es", "esta", "este", "ha", "la", "las",
        "lo", "los", "mas", "o", "para", "por", "que", "se", "sin", "su", "sus", "un", "una", "y",
    },
    "pt": {
        "a", "as", "com", "da", "das", "de", "do", "dos", "e", "em", "na", "nas", "no", "nos", "o",
        "os", "ou", "para", "por", "que", "se", "sem", "um", "uma",
    },
}


def get_stopwords(language: str | None = None) -> set[str]:
    if language and language in STOPWORDS_BY_LANGUAGE:
        return set(STOPWORDS_BY_LANGUAGE[language])
    merged = set()
    for values in STOPWORDS_BY_LANGUAGE.values():
        merged.update(values)
    return merged


def _valid_ngram(tokens: list[str], stopwords: set[str]) -> bool:
    if not tokens:
        return False
    if any(len(token) <= 1 for token in tokens):
        return False
    if tokens[0] in stopwords or tokens[-1] in stopwords:
        return False
    return True


def extract_keywords_simple(
    text: str,
    *,
    language: str | None = None,
    top_n: int = 8,
    ngram_range: tuple[int, int] = (1, 2),
) -> list[str]:
    tokens = tokenize_text(text, aggressive=True, language=language)
    if not tokens:
        return []

    stopwords = get_stopwords(language)
    min_n, max_n = ngram_range
    candidates: Counter[str] = Counter()

    for size in range(min_n, max_n + 1):
        for index in range(0, len(tokens) - size + 1):
            ngram_tokens = tokens[index : index + size]
            if not _valid_ngram(ngram_tokens, stopwords):
                continue
            candidate = " ".join(ngram_tokens)
            score = size
            if size > 1:
                score += 1
            candidates[candidate] += score

    ranked = sorted(candidates.items(), key=lambda item: (-item[1], item[0]))
    return [keyword for keyword, _score in ranked[:top_n]]


def extract_keywords_tfidf(
    texts: Iterable[str],
    *,
    language: str | None = None,
    top_n: int = 8,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int | float = 1,
    max_df: int | float = 1.0,
) -> list[list[str]]:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "TF-IDF extraction requires scikit-learn. Install the optional NLP dependencies first."
        ) from exc

    corpus = [normalize_text(text) for text in texts]
    if not corpus:
        return []
    if not any(item.strip() for item in corpus):
        return [[] for _ in corpus]

    vectorizer = TfidfVectorizer(
        stop_words=sorted(get_stopwords(language)),
        ngram_range=ngram_range,
        token_pattern=r"(?u)\b[a-z0-9][a-z0-9'\-]+\b",
        lowercase=False,
        min_df=min_df,
        max_df=max_df,
    )
    try:
        matrix = vectorizer.fit_transform(corpus)
    except ValueError as exc:
        if "After pruning, no terms remain" not in str(exc):
            raise
        return [
            extract_keywords_simple(
                text,
                language=language,
                top_n=top_n,
                ngram_range=ngram_range,
            )
            for text in corpus
        ]
    features = vectorizer.get_feature_names_out()
    rows: list[list[str]] = []

    for row_index in range(matrix.shape[0]):
        row = matrix.getrow(row_index)
        pairs = zip(row.indices, row.data)
        ranked = sorted(pairs, key=lambda item: (-item[1], features[item[0]]))
        rows.append([features[index] for index, _score in ranked[:top_n]])

    return rows


@lru_cache(maxsize=4)
def _get_keybert_model(keybert_model: str):
    from keybert import KeyBERT

    return KeyBERT(model=keybert_model)


def extract_keywords_keybert(
    texts: Iterable[str],
    *,
    language: str | None = None,
    top_n: int = 8,
    ngram_range: tuple[int, int] = (1, 2),
    keybert_model: str = DEFAULT_KEYBERT_MODEL,
    keybert_batch_size: int = 16,
) -> list[list[str]]:
    try:
        import keybert  # noqa: F401
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "KeyBERT extraction requires keybert and its model dependencies. Install the optional NLP dependencies first."
        ) from exc

    model = _get_keybert_model(keybert_model)
    stop_words = sorted(get_stopwords(language))
    normalized_texts = [normalize_text(text) for text in texts]
    results: list[list[str]] = [[] for _ in normalized_texts]
    non_empty_rows = [(index, text) for index, text in enumerate(normalized_texts) if text]

    if not non_empty_rows:
        return results

    batch_size = max(1, keybert_batch_size)
    for start in range(0, len(non_empty_rows), batch_size):
        batch = non_empty_rows[start : start + batch_size]
        batch_texts = [text for _index, text in batch]
        extracted_batch = model.extract_keywords(
            batch_texts,
            keyphrase_ngram_range=ngram_range,
            stop_words=stop_words,
            top_n=top_n,
        )
        for (index, _text), extracted in zip(batch, extracted_batch):
            results[index] = [keyword for keyword, _score in extracted]
    return results


def _group_articles_by_language(articles: list[dict]) -> dict[str, list[tuple[int, dict]]]:
    grouped: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for index, article in enumerate(articles):
        language = (article.get("lang") or "unknown").lower()
        grouped[language].append((index, article))
    return grouped


def extract_keywords_batch(
    articles: list[dict],
    *,
    method: str = "simple",
    top_n: int = 8,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int | float = 1,
    max_df: int | float = 1.0,
    keybert_model: str = DEFAULT_KEYBERT_MODEL,
    keybert_batch_size: int = 16,
) -> list[list[str]]:
    texts = [article.get("normalized_input_text", "") for article in articles]
    if method == "simple":
        return [
            extract_keywords_simple(
                text,
                language=(article.get("lang") or "").lower() or None,
                top_n=top_n,
                ngram_range=ngram_range,
            )
            for article, text in zip(articles, texts)
        ]

    grouped = _group_articles_by_language(articles)
    results: list[list[str]] = [[] for _ in articles]

    for language, rows in grouped.items():
        group_texts = [row[1].get("normalized_input_text", "") for row in rows]
        normalized_language = language if language in STOPWORDS_BY_LANGUAGE else None

        if method == "tfidf":
            group_keywords = extract_keywords_tfidf(
                group_texts,
                language=normalized_language,
                top_n=top_n,
                ngram_range=ngram_range,
                min_df=min_df,
                max_df=max_df,
            )
        elif method == "keybert":
            group_keywords = extract_keywords_keybert(
                group_texts,
                language=normalized_language,
                top_n=top_n,
                ngram_range=ngram_range,
                keybert_model=keybert_model,
                keybert_batch_size=keybert_batch_size,
            )
        else:
            raise ValueError(f"Unknown NLP extraction method: {method}")

        for (index, _article), keywords in zip(rows, group_keywords):
            results[index] = keywords

    return results
