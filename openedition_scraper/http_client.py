import hashlib
import json
import time

import requests
from bs4 import BeautifulSoup
from requests import HTTPError, RequestException


REQUEST_TIMEOUT = 30
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    )
}


def build_session():
    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
    return session


def solve_anubis_challenge(session, response):
    soup = BeautifulSoup(response.text, "html.parser")
    challenge_node = soup.select_one("#anubis_challenge")
    if challenge_node is None:
        return

    challenge_data = json.loads(challenge_node.text)
    base_prefix = json.loads(soup.select_one("#anubis_base_prefix").text)
    challenge = challenge_data["challenge"]
    difficulty = challenge_data["rules"]["difficulty"]
    full_bytes = difficulty // 2
    half_byte = difficulty % 2
    nonce = 0
    started_at = time.time()

    while True:
        digest = hashlib.sha256(f"{challenge['randomData']}{nonce}".encode()).digest()
        has_required_prefix = all(byte == 0 for byte in digest[:full_bytes])
        if has_required_prefix and (not half_byte or digest[full_bytes] >> 4 == 0):
            break
        nonce += 1

    session.get(
        f"https://journals.openedition.org{base_prefix}/.within.website/x/cmd/anubis/api/pass-challenge",
        params={
            "id": challenge["id"],
            "response": digest.hex(),
            "nonce": nonce,
            "redir": response.url,
            "elapsedTime": int((time.time() - started_at) * 1000),
        },
        timeout=REQUEST_TIMEOUT,
    )


def fetch_page(session, url, *, max_attempts=3):
    for attempt in range(max_attempts):
        try:
            response = session.get(url, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
        except HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else None
            should_retry = status_code is not None and status_code >= 500 and attempt < max_attempts - 1
            if should_retry:
                time.sleep(1 + attempt)
                continue
            raise
        except RequestException:
            if attempt < max_attempts - 1:
                time.sleep(1 + attempt)
                continue
            raise

        if 'id="anubis_challenge"' not in response.text:
            return response

        solve_anubis_challenge(session, response)

        if attempt == max_attempts - 1:
            break

    raise RuntimeError(f"Unable to bypass Anubis challenge for {url}")
