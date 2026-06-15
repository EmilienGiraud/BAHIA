from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import requests

from openedition_scraper.db import MongoBackend
from openedition_scraper.nlp.preprocess import normalize_keyword


PACTOLS_BASE_URL = "https://pactols.frantiq.fr"
PACTOLS_SOURCE_URL = "https://pactols.frantiq.fr/index.xhtml"
PACTOLS_LICENSE = "ODbL"
PACTOLS_CREDIT = "CNRS-Frantiq"
DEFAULT_OUTPUT_PATH = Path("files/thesaurus/pactols/pactols_concepts_fr.json")
THESAURI = {
    "TH_1": "Pactols_Sujets",
    "th17": "Pactols_Lieux",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Import French PACTOLS concepts from the public Opentheso API.")
    parser.add_argument("--input", type=Path, help="Reuse an existing PACTOLS JSON export instead of downloading it.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--thesaurus",
        action="append",
        choices=sorted(THESAURI),
        dest="thesauri",
        help="PACTOLS thesaurus ID to import. Repeat the option to import several. Defaults to both.",
    )
    parser.add_argument("--language", default="fr")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--mongo", action="store_true", help="Also replace the PACTOLS concepts in MongoDB.")
    return parser.parse_args()


def fetch_json(session: requests.Session, url: str, *, timeout: int):
    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    return response.json()


def is_usable_label(label: str) -> bool:
    value = label.strip()
    if not value:
        return False
    return not value.startswith(("[", "~"))


def build_concept(raw: dict, *, thesaurus_id: str, thesaurus_name: str, language: str) -> dict | None:
    pref_label = str(raw.get("prefLabel") or "").strip()
    concept_id = str(raw.get("conceptId") or "").strip()
    if not concept_id or not is_usable_label(pref_label):
        return None

    ark_id = str(raw.get("arkId") or "").strip()
    return {
        "source": "pactols",
        "thesaurus_id": thesaurus_id,
        "thesaurus_name": thesaurus_name,
        "concept_id": concept_id,
        "ark_id": ark_id,
        "ark_uri": f"https://ark.frantiq.fr/ark:/{ark_id}" if ark_id else "",
        "uri": f"{PACTOLS_BASE_URL}/?idc={concept_id}&idt={thesaurus_id}",
        "language": language,
        "pref_label": pref_label,
        "normalized_label": normalize_keyword(pref_label, aggressive=True, language=language),
        "notation": str(raw.get("notation") or "").strip(),
    }


def fetch_pactols(
    *,
    thesauri: list[str] | None = None,
    language: str = "fr",
    timeout: int = 180,
) -> dict:
    selected_thesauri = thesauri or list(THESAURI)
    session = requests.Session()
    session.headers.update({"User-Agent": "openedition-keyword-scraper/0.1 PACTOLS importer"})

    concepts = []
    thesaurus_meta = []
    for thesaurus_id in selected_thesauri:
        thesaurus_name = THESAURI[thesaurus_id]
        flat_url = f"{PACTOLS_BASE_URL}/openapi/v1/thesaurus/{thesaurus_id}/flatlist?lang={language}"
        update_url = f"{PACTOLS_BASE_URL}/openapi/v1/thesaurus/{thesaurus_id}/lastupdate"
        raw_concepts = fetch_json(session, flat_url, timeout=timeout)
        last_update_payload = fetch_json(session, update_url, timeout=timeout)

        imported_count = 0
        excluded_count = 0
        for raw_concept in raw_concepts:
            concept = build_concept(
                raw_concept,
                thesaurus_id=thesaurus_id,
                thesaurus_name=thesaurus_name,
                language=language,
            )
            if concept is None:
                excluded_count += 1
                continue
            concepts.append(concept)
            imported_count += 1

        thesaurus_meta.append(
            {
                "thesaurus_id": thesaurus_id,
                "thesaurus_name": thesaurus_name,
                "api_url": flat_url,
                "last_update": last_update_payload.get("lastUpdate"),
                "raw_concept_count": len(raw_concepts),
                "imported_concept_count": imported_count,
                "excluded_label_count": excluded_count,
            }
        )

    concepts.sort(key=lambda item: (item["thesaurus_id"], item["pref_label"].casefold(), item["concept_id"]))
    return {
        "meta": {
            "source": "pactols",
            "source_name": "Thésaurus PACTOLS",
            "source_url": PACTOLS_SOURCE_URL,
            "api_base_url": PACTOLS_BASE_URL,
            "credit": PACTOLS_CREDIT,
            "license": PACTOLS_LICENSE,
            "language": language,
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "concept_count": len(concepts),
            "thesauri": thesaurus_meta,
        },
        "concepts": concepts,
    }


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    if args.input:
        with args.input.open(encoding="utf-8") as handle:
            payload = json.load(handle)
    else:
        payload = fetch_pactols(thesauri=args.thesauri, language=args.language, timeout=args.timeout)
    write_json(args.output, payload)

    mongo_imported = False
    if args.mongo:
        backend = MongoBackend()
        backend.ping()
        backend.write_thesaurus("pactols", payload)
        backend.close()
        mongo_imported = True

    print(
        json.dumps(
            {
                "output": str(args.output),
                "concept_count": payload["meta"]["concept_count"],
                "thesauri": payload["meta"]["thesauri"],
                "mongo_imported": mongo_imported,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
