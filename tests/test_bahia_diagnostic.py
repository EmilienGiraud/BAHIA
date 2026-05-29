from __future__ import annotations

import unittest

from openedition_scraper.bahia.diagnostic import (
    build_diagnostic,
    classify_keyword,
    compute_lexical_scores,
    detect_article_duplicate_issues,
    extract_zones,
)


class BahiaDiagnosticTests(unittest.TestCase):
    def test_extract_zones_uses_first_and_last_significant_paragraph(self):
        article = {
            "title": "Titre",
            "subtitle": "Sous-titre",
            "abstracts": {"fr": "Résumé"},
            "fulltext_paragraphs": [
                "Court.",
                "Premier paragraphe significatif sur les archives coloniales et les pratiques de terrain.",
                "Dernier paragraphe significatif sur la conclusion, les enjeux documentaires et la validation éditoriale.",
            ],
        }

        zones = extract_zones(article)

        self.assertEqual(zones["title"], "Titre")
        self.assertEqual(zones["abstract"], "Résumé")
        self.assertTrue(zones["introduction"].startswith("Premier paragraphe"))
        self.assertTrue(zones["conclusion"].startswith("Dernier paragraphe"))

    def test_compute_lexical_scores_rewards_key_zones(self):
        zones = {
            "title": "Archives coloniales",
            "subtitle": "",
            "abstract": "Cet article porte sur les archives coloniales.",
            "introduction": "",
            "conclusion": "",
            "fulltext": "",
        }

        scores = compute_lexical_scores("archives coloniales", zones, language="fr")

        self.assertEqual(scores["lexical_score"], 1.0)
        self.assertEqual(scores["structural_score"], 1.0)
        self.assertEqual(scores["structural_scores"]["title"], 1.0)
        self.assertEqual(scores["structural_scores"]["abstract"], 0.54)
        self.assertEqual(scores["structural_scores"]["fulltext"], 0.0)
        self.assertEqual(scores["best_lexical_zone"], "title")
        self.assertTrue(scores["zone_presence"]["title"])

    def test_classify_keyword_distinguishes_distance_cases(self):
        self.assertEqual(
            classify_keyword(
                source_category="specialized",
                lexical_score=1.0,
                structural_score=0.45,
                tfidf_similarity_score=0.1,
                text_distance=0.55,
                controlled_match_type="none",
                global_frequency=1,
                is_generic=False,
            ),
            "extractif",
        )
        self.assertEqual(
            classify_keyword(
                source_category="specialized",
                lexical_score=0.0,
                structural_score=0.0,
                embedding_similarity_score=0.8,
                text_distance=0.2,
                controlled_match_type="none",
                global_frequency=1,
                is_generic=False,
            ),
            "reformulatif",
        )
        self.assertEqual(
            classify_keyword(
                source_category="specialized",
                lexical_score=0.0,
                structural_score=0.0,
                tfidf_similarity_score=0.0,
                embedding_similarity_score=0.0,
                text_distance=1.0,
                controlled_match_type="none",
                global_frequency=1,
                is_generic=False,
            ),
            "a_verifier",
        )

    def test_detect_duplicate_general_specialized(self):
        rows = [
            {
                "article_id": 1,
                "keyword": "Patrimoine",
                "normalized_keyword": "patrimoine",
                "source": "gemma",
                "source_category": "general",
            },
            {
                "article_id": 1,
                "keyword": "patrimoine",
                "normalized_keyword": "patrimoine",
                "source": "gemma",
                "source_category": "specialized",
            },
        ]

        issues = detect_article_duplicate_issues(rows)

        self.assertEqual(issues[0]["issue_type"], "duplicate_general_specialized")

    def test_build_diagnostic_creates_rows_and_summary_without_llm_call(self):
        articles = [
            {
                "article_id": 1,
                "review_slug": "terrain",
                "lang": "fr",
                "title": "Archives coloniales",
                "abstracts": {"fr": "Un article sur les archives coloniales."},
                "fulltext_paragraphs": [
                    "Les archives coloniales structurent l'enquête et les pratiques documentaires.",
                    "La conclusion revient sur les archives coloniales.",
                ],
                "source_keywords": ["archives coloniales"],
            }
        ]
        llm_payload = {
            "meta": {"prompt_version": "test"},
            "results": [
                {
                    "article_id": 1,
                    "llm_response": {
                        "general_keywords": ["Archives"],
                        "specialized_keywords": ["archives coloniales"],
                    },
                    "reference_keywords": ["archives coloniales"],
                }
            ],
        }

        payload = build_diagnostic(articles, llm_payload, semantic_backend="none")

        self.assertEqual(payload["summary"]["article_count"], 1)
        self.assertEqual(payload["summary"]["source_counts"]["human"], 1)
        self.assertEqual(payload["summary"]["source_counts"]["general"], 1)
        self.assertEqual(payload["summary"]["source_counts"]["specialized"], 1)
        self.assertEqual(payload["rows"][0]["external_alignment_status"], "not_evaluated")
        self.assertIn("structural_score_title", payload["rows"][0])
        self.assertIn("tfidf_similarity_score", payload["rows"][0])
        self.assertIn("embedding_similarity_score", payload["rows"][0])


if __name__ == "__main__":
    unittest.main()
