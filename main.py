from openedition_scraper.html_utils import (
    clean_text,
    extract_document_id,
    extract_issue_number_and_date,
    get_meta_content,
    get_meta_contents,
    to_int_from_href,
)
from openedition_scraper.http_client import DEFAULT_HEADERS, REQUEST_TIMEOUT, build_session, fetch_page
from openedition_scraper.scrape import build_direct_journal_url, get_urls, main, scrape_data


if __name__ == "__main__":
    main()
