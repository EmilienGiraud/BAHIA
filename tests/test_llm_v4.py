from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from openedition_scraper.llm.pipeline import extract_keywords_from_response, process_articles
from openedition_scraper.llm.prompts import PROMPT_VERSION, build_keyword_prompt
from openedition_scraper.llm.vocabulary import (
    align_keyword_to_vocabulary,
    build_controlled_vocabulary,
    build_controlled_vocabulary_from_concepts,
    rank_vocabulary_candidates,
)


class ControlledVocabularyTests(unittest.TestCase):
    def setUp(self):
        self.articles = [
            {
                "review_slug": "terrain",
                "lang": "fr",
                "source_keywords": ["recomposition familiale", "espace domestique", "intimité"],
            },
            {
                "review_slug": "terrain",
                "lang": "fr",
                "source_keywords": ["recomposition familiale", "autonomie"],
            },
        ]
        self.vocabulary = build_controlled_vocabulary(self.articles)

    def test_exact_match_is_preserved(self):
        detail = align_keyword_to_vocabulary(
            "recomposition familiale",
            vocabulary=self.vocabulary,
            language="fr",
            fuzzy_threshold=90,
        )
        self.assertEqual(detail["match_type"], "strict")
        self.assertEqual(detail["matched_keyword"], "recomposition familiale")

    def test_morphological_match_uses_aggressive_normalization(self):
        detail = align_keyword_to_vocabulary(
            "espaces domestiques",
            vocabulary=self.vocabulary,
            language="fr",
            fuzzy_threshold=90,
        )
        self.assertEqual(detail["match_type"], "aggressive")
        self.assertEqual(detail["matched_keyword"], "espace domestique")

    def test_frequency_breaks_ties(self):
        detail = align_keyword_to_vocabulary(
            "recomposition familiales",
            vocabulary=self.vocabulary,
            language="fr",
            fuzzy_threshold=70,
        )
        self.assertEqual(detail["matched_keyword"], "recomposition familiale")

    def test_external_candidate_ranking_filters_noisy_pactols_terms(self):
        concepts = [
            {"pref_label": "patrimoine", "source": "pactols", "thesaurus_id": "TH_1", "thesaurus_name": "Pactols_Sujets"},
            {"pref_label": "carnet de terrain", "source": "pactols", "thesaurus_id": "TH_1", "thesaurus_name": "Pactols_Sujets"},
            {"pref_label": "anthropologie de terrain", "source": "pactols", "thesaurus_id": "TH_1", "thesaurus_name": "Pactols_Sujets"},
            {"pref_label": "maïs", "source": "pactols", "thesaurus_id": "TH_1", "thesaurus_name": "Pactols_Sujets"},
            {"pref_label": "culture des Terramares", "source": "pactols", "thesaurus_id": "TH_1", "thesaurus_name": "Pactols_Sujets"},
            {"pref_label": "Cultures", "source": "pactols", "thesaurus_id": "th17", "thesaurus_name": "Pactols_Lieux"},
            {"pref_label": "Hommes", "source": "pactols", "thesaurus_id": "th17", "thesaurus_name": "Pactols_Lieux"},
            {"pref_label": "Rome", "source": "pactols", "thesaurus_id": "th17", "thesaurus_name": "Pactols_Lieux"},
        ]
        vocabulary = build_controlled_vocabulary_from_concepts(concepts, vocabulary_id="pactols", language="fr")
        text = (
            "Mais ce terrain parle du patrimoine ethnologique, des carnets de terrain, "
            "des hommes de terrain et des cultures du pays. Rome est aussi mentionnée."
        )

        candidates = rank_vocabulary_candidates(text, vocabulary=vocabulary, language="fr", limit=20)
        labels = [candidate["original"] for candidate in candidates]

        self.assertIn("patrimoine", labels)
        self.assertIn("carnet de terrain", labels)
        self.assertIn("anthropologie de terrain", labels)
        self.assertIn("Rome", labels)
        self.assertNotIn("maïs", labels)
        self.assertNotIn("culture des Terramares", labels)
        self.assertNotIn("Cultures", labels)
        self.assertNotIn("Hommes", labels)


class LlmPipelineV4Tests(unittest.TestCase):
    def test_prompt_requests_only_keyword_lists(self):
        prompt = build_keyword_prompt(
            title="Recomposer l'espace domestique",
            subtitle="",
            language="fr",
            input_text="Le texte traite de la famille, de l'intimité et du logement.",
            top_n=5,
            max_input_chars=1000,
        )

        self.assertEqual(PROMPT_VERSION, "documentary_keywords_v7_general_specialized")
        self.assertNotIn('"selection_explanation"', prompt)
        self.assertNotIn('"selection_method"', prompt)
        self.assertIn("pas d'explication hors du JSON", prompt)

    def test_prompt_can_restrict_keywords_to_an_allowed_list(self):
        prompt = build_keyword_prompt(
            title="Recomposer l'espace domestique",
            subtitle="",
            language="fr",
            input_text="Le texte traite de la famille et du logement.",
            top_n=5,
            max_input_chars=1000,
            allowed_keywords=["famille", "habitat"],
        )

        self.assertIn("THESAURUS PACTOLS AUTORISE POUR LE CHOIX DES MOTS-CLES", prompt)
        self.assertIn('"famille"', prompt)
        self.assertIn("tu dois choisir les mots-cles uniquement dans le thesaurus PACTOLS", prompt)
        self.assertIn("ne produire aucun terme absent de ce thesaurus", prompt)

    def test_extract_keywords_from_response_keeps_raw_and_cleaned(self):
        raw, cleaned = extract_keywords_from_response(
            {"keywords": ["1. article", "article", "famille", "familles"]},
            top_n=5,
            language="fr",
        )
        self.assertEqual(raw, ["1. article", "article", "famille", "familles"])
        self.assertEqual(cleaned, ["famille"])

    def test_extract_keywords_from_response_accepts_general_and_specialized_lists(self):
        raw, cleaned = extract_keywords_from_response(
            {
                "general_keywords": ["parenté", "jeunesse", "société", "article", "autonomie"],
                "specialized_keywords": ["départ du foyer", "logement familial", "parenté"],
                "selection_explanation": {
                    "general_keywords": "Les catégories situent l'article.",
                    "specialized_keywords": "Les termes précis viennent du contenu central.",
                    "selection_method": "Choix par centralité documentaire.",
                },
            },
            top_n=5,
            language="fr",
        )
        self.assertEqual(
            raw,
            [
                "parenté",
                "jeunesse",
                "société",
                "article",
                "autonomie",
                "départ du foyer",
                "logement familial",
                "parenté",
            ],
        )
        self.assertEqual(
            cleaned,
            ["parenté", "jeunesse", "société", "autonomie", "départ du foyer", "logement familial"],
        )

    @patch("openedition_scraper.llm.pipeline.OllamaClient.generate")
    def test_process_articles_uses_controlled_vocabulary_and_fallback(self, mock_generate):
        articles = [
            {
                "review_slug": "terrain",
                "article_id": 1,
                "lang": "fr",
                "title": "Recomposer l'espace domestique",
                "subtitle": "",
                "abstract": "Le texte traite de la famille, de l'intimité et du logement.",
                "fulltext": "La recomposition familiale reconfigure l'espace domestique et l'intimité.",
                "source_keywords": ["recomposition familiale", "espace domestique", "intimité"],
            },
            {
                "review_slug": "terrain",
                "article_id": 2,
                "lang": "fr",
                "title": "Quitter ses parents",
                "subtitle": "",
                "abstract": "Le texte porte sur l'autonomie des jeunes et les relations intergénérationnelles.",
                "fulltext": "Les jeunes cherchent l'autonomie et négocient leur départ du domicile parental.",
                "source_keywords": ["autonomie", "départ", "relations intergénérationnelles"],
            },
        ]
        mock_generate.side_effect = [
            '{"keywords": ["famille", "espaces domestiques", "intimite"], "selection_explanation": {"general_keywords": "Catégories larges.", "specialized_keywords": "Termes centraux.", "selection_method": "Centralité et présence dans le texte."}}',
            '{"keywords": ["autonomie", "jeunes", "depart"]}',
        ]

        payload = process_articles(
            articles,
            top_n=3,
            controlled_vocabulary=True,
            rerank_with_tfidf=False,
            compact=False,
        )

        first_result = payload["results"][0]
        self.assertEqual(set(first_result["final_keywords"]), {"espace domestique", "intimité", "famille"})
        self.assertEqual(
            first_result["llm_response"]["selection_explanation"]["selection_method"],
            "Centralité et présence dans le texte.",
        )
        self.assertEqual(first_result["alignment_details"][1]["match_type"], "aggressive")
        self.assertGreater(payload["summary"]["pipeline"]["controlled_alignment_rate"], 0.0)
        self.assertIn("pipeline", payload["summary"])
        self.assertIn("error_types", payload["summary"])

    @patch("openedition_scraper.llm.pipeline.OllamaClient.generate")
    def test_process_articles_accepts_hybrid_tfidf_mode(self, mock_generate):
        articles = [
            {
                "review_slug": "terrain",
                "article_id": 1,
                "lang": "fr",
                "title": "Le logement familial",
                "subtitle": "",
                "abstract": "Le logement familial structure l'intimité et la parenté.",
                "fulltext": "Le logement familial structure l'intimité, la parenté et l'espace domestique.",
                "source_keywords": ["espace domestique", "intimité"],
            },
            {
                "review_slug": "terrain",
                "article_id": 2,
                "lang": "fr",
                "title": "Départ et autonomie",
                "subtitle": "",
                "abstract": "L'autonomie des jeunes est liée au départ du foyer.",
                "fulltext": "L'autonomie et le départ organisent les relations intergénérationnelles.",
                "source_keywords": ["autonomie", "départ"],
            },
        ]
        mock_generate.side_effect = [
            '{"keywords": ["logement", "parenté", "intimité"]}',
            '{"keywords": ["autonomie", "depart", "jeunesse"]}',
        ]

        payload = process_articles(
            articles,
            top_n=3,
            controlled_vocabulary=True,
            rerank_with_tfidf=True,
            tfidf_candidate_count=4,
            compact=False,
        )

        self.assertTrue(payload["meta"]["rerank_with_tfidf"])
        self.assertEqual(payload["meta"]["tfidf_candidate_count"], 4)
        self.assertEqual(len(payload["results"][0]["tfidf_candidates"]), 4)

    @patch("openedition_scraper.llm.pipeline.OllamaClient.generate")
    def test_strict_external_vocabulary_discards_non_controlled_keywords(self, mock_generate):
        articles = [
            {
                "review_slug": "cal",
                "article_id": 1,
                "lang": "fr",
                "title": "Famille et habitat",
                "subtitle": "",
                "abstract": "Le texte traite de la famille et de l'habitat.",
                "fulltext": "La famille habite un espace domestique.",
                "source_keywords": ["famille"],
            }
        ]
        vocabulary_payload = {
            "meta": {"source": "pactols", "language": "fr"},
            "concepts": [
                {
                    "source": "pactols",
                    "thesaurus_id": "TH_1",
                    "thesaurus_name": "Pactols_Sujets",
                    "concept_id": "1",
                    "pref_label": "famille",
                    "ark_id": "26678/example",
                },
                {
                    "source": "pactols",
                    "thesaurus_id": "TH_1",
                    "thesaurus_name": "Pactols_Sujets",
                    "concept_id": "2",
                    "pref_label": "habitat",
                    "ark_id": "26678/example2",
                },
            ],
        }
        mock_generate.return_value = json.dumps(
            {
                "general_keywords": ["famille", "mot inventé"],
                "specialized_keywords": ["habitat"],
            },
            ensure_ascii=False,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            vocabulary_path = Path(tmp_dir) / "pactols.json"
            vocabulary_path.write_text(json.dumps(vocabulary_payload), encoding="utf-8")
            payload = process_articles(
                articles,
                top_n=2,
                controlled_vocabulary_path=vocabulary_path,
                strict_controlled_vocabulary=True,
                controlled_vocabulary_candidate_count=10,
                compact=False,
            )

        result = payload["results"][0]
        self.assertEqual(result["llm_response"]["general_keywords"], ["famille"])
        self.assertEqual(result["llm_response"]["specialized_keywords"], ["habitat"])
        self.assertEqual(set(result["final_keywords"]), {"famille", "habitat"})
        self.assertTrue(all(item["source"] == "pactols" for item in result["controlled_concepts"]))


if __name__ == "__main__":
    unittest.main()
