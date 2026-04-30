import re
import unicodedata


_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(value):
    if value is None:
        return None
    text = value.get_text(" ", strip=True) if hasattr(value, "get_text") else str(value)
    text = " ".join(text.replace("\xa0", " ").split())
    return text or None


def get_meta_contents(soup, name):
    return [
        clean_text(meta.get("content"))
        for meta in soup.find_all("meta", attrs={"name": name})
        if clean_text(meta.get("content"))
    ]


def get_meta_content(soup, name):
    values = get_meta_contents(soup, name)
    return values[0] if values else None


def to_int_from_href(href):
    if not href:
        return None
    fragment = href.rstrip("/").split("/")[-1]
    return int(fragment) if fragment.isdigit() else None


def extract_document_id(value):
    if not value:
        return None
    fragment = str(value).rstrip("/").split("/")[-1]
    if fragment.isdigit():
        return int(fragment)
    if "." in fragment:
        tail = fragment.split(".")[-1]
        if tail.isdigit():
            return int(tail)
    return None


def extract_issue_number_and_date(number_node):
    if number_node is None:
        return None, None

    issue_number = clean_text(number_node.contents[0]) if number_node.contents else clean_text(number_node)
    period = clean_text(number_node.find("span", {"class": "period"}))
    if period and period.startswith("|"):
        period = period[1:].strip()
    return issue_number, period


def normalize_label(value):
    text = clean_text(value)
    if not text:
        return None
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def clean_paragraph_text(value):
    text = clean_text(value)
    if not text:
        return None

    # OpenEdition often prefixes online paragraphs with a paragraph number.
    if re.match(r"^\d+\s+\S+", text):
        text = re.sub(r"^\d+\s+", "", text, count=1)

    text = text.strip(" \n\t\r-")
    return text or None
