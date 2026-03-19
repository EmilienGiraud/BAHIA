from urllib.parse import urljoin

from bs4 import BeautifulSoup

from openedition_scraper.html_utils import (
    clean_text,
    extract_document_id,
    extract_issue_number_and_date,
    get_meta_content,
    to_int_from_href,
)


def extract_abstract(soup, article_id, lang):
    abstract = soup.find("div", {"id": f"abstract-{article_id}-{lang}"})
    return clean_text(abstract)


def extract_article(content, lang, article_id, authors_manager, source_url=None):
    soup = BeautifulSoup(content, "html.parser")
    data = {}

    doi = soup.find("div", {"id": "doi"})
    journal_link = soup.select_one("#docTopParent a")
    category = soup.select_one("#docSubParent .souspartie")
    pagination = soup.find("div", {"id": "docPagination"})
    license_block = soup.find("div", {"id": "license"})

    data["url"] = clean_text(doi)
    data["journals"] = to_int_from_href(journal_link.get("href") if journal_link else None)
    data["title"] = clean_text(soup.select_one("#docTitle .text")) or get_meta_content(soup, "citation_title")
    data["subtitle"] = clean_text(soup.find("div", {"id": "docSubtitle"}))
    data["categorie"] = clean_text(category)
    data["pages"] = clean_text(pagination)

    data["authors"] = []
    authors_block = soup.find("div", {"id": "authors"})
    if authors_block:
        for child in authors_block.find_all("h3", recursive=False):
            fullname = clean_text(child)
            description = child.find_next_sibling("p")
            data["authors"].append(authors_manager.add_author(fullname, clean_text(description)))

    data["topics"] = []
    data["places"] = []
    data["keyword"] = {"fr": [], "en": [], "es": []}

    data["license"] = None
    if license_block:
        for link in license_block.find_all("a"):
            href = link.get("href", "")
            label = clean_text(link)
            if "creativecommons.org" in href and label:
                data["license"] = label
                break

    data["resume"] = {
        "fr": extract_abstract(soup, article_id, "fr"),
        "en": extract_abstract(soup, article_id, "en"),
        "es": extract_abstract(soup, article_id, "es"),
    }
    data["traduction_from"] = None
    data["lang"] = lang

    identifier = extract_document_id(article_id) or extract_document_id(source_url) or article_id
    return data, identifier


def extract_journal(content, authors_manager, review, source_url=None):
    soup = BeautifulSoup(content, "html.parser")
    data = {}

    doi = soup.find("div", {"id": "doi"})
    journal_id = extract_document_id(clean_text(doi)) or extract_document_id(source_url)
    title_node = soup.select_one("#publiTitle .title")
    number_node = soup.select_one("#publiTitle .number")
    director_block = soup.find("div", {"id": "publiDirector"})
    intro_id = f"intro-{journal_id}"

    data["url"] = clean_text(doi)
    data["num"], data["date"] = extract_issue_number_and_date(number_node)

    data["title"] = {
        "fr": clean_text(title_node) or get_meta_content(soup, "DC.title"),
        "en": clean_text(soup.select_one("#publiAltertitle [lang='en']")),
        "es": clean_text(soup.select_one("#publiAltertitle [lang='es']")),
    }

    article_ids = []
    article_entries = []
    summary_root = soup.find("ul", {"class": "summary"})
    if summary_root:
        for item in summary_root.find_all("li", {"class": "textes"}):
            title_link = item.select_one("div.title a[href]")
            if title_link is None:
                continue
            article_id = to_int_from_href(title_link.get("href"))
            if article_id is None:
                continue
            title_text = clean_text(title_link) or ""
            if "Extraits sonores" in title_text or "de presse" in title_text:
                continue
            article_ids.append(article_id)
            article_entries.append(
                {
                    "url": urljoin(review.base_url, title_link["href"]),
                    "lang": title_link.get("lang") or title_link.get("hreflang") or "fr",
                }
            )

    data["articles"] = article_ids
    data["_articles"] = article_entries
    data["isbn"] = clean_text(soup.find("div", {"id": "publiISBN"}))

    data["direction"] = []
    if director_block:
        for strong in director_block.find_all("strong"):
            for fullname in clean_text(strong).split(" et "):
                if fullname:
                    data["direction"].append(authors_manager.add_author(fullname, None))

    data["intro"] = {
        "fr": clean_text(soup.find("div", {"id": f"{intro_id}-fr"})),
        "en": clean_text(soup.find("div", {"id": f"{intro_id}-en"})),
        "es": clean_text(soup.find("div", {"id": f"{intro_id}-es"})),
    }

    return data, journal_id
