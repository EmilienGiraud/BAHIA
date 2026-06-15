from __future__ import annotations

import json
from textwrap import dedent


PROMPT_VERSION = "documentary_keywords_v7_general_specialized"


def truncate_text(text: str, *, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0].strip()


def build_keyword_prompt(
    *,
    title: str | None,
    subtitle: str | None,
    language: str | None,
    input_text: str,
    top_n: int,
    max_input_chars: int,
    allowed_keywords: list[str] | None = None,
) -> str:
    excerpt = truncate_text(input_text, max_chars=max_input_chars)
    keyword_count = max(1, top_n)
    total_keyword_count = keyword_count * 2
    controlled_vocabulary_block = ""
    if allowed_keywords:
        controlled_vocabulary_block = dedent(
            f"""

            THESAURUS PACTOLS AUTORISE POUR LE CHOIX DES MOTS-CLES:
            {json.dumps(allowed_keywords, ensure_ascii=False)}

            CONTRAINTE ABSOLUE SUR LE THESAURUS:
            - tu dois choisir les mots-cles uniquement dans le thesaurus PACTOLS ci-dessus
            - chaque mot-cle doit etre copie exactement depuis la liste PACTOLS autorisee
            - ne produire aucun terme absent de ce thesaurus
            - si la liste ne permet pas de remplir une categorie, produire moins de mots-cles plutot que d'inventer
            """
        ).rstrip()

    return dedent(
        f"""
        TACHE: choisir des mots-cles DOCUMENTAIRES pour indexer un article OpenEdition.

        REPONSE OBLIGATOIRE:
        Retourne uniquement ce JSON, sans phrase avant ou apres:
        {{
          "general_keywords": ["mot-cle general 1", "mot-cle general 2", "mot-cle general 3", "mot-cle general 4", "mot-cle general 5"],
          "specialized_keywords": ["mot-cle specialise 1", "mot-cle specialise 2", "mot-cle specialise 3", "mot-cle specialise 4", "mot-cle specialise 5"]
        }}

        CONTRAINTES:
        - exactement {keyword_count} mots-cles dans "general_keywords"
        - exactement {keyword_count} mots-cles dans "specialized_keywords"
        - exactement {total_keyword_count} mots-cles au total
        - ne pas inclure d'explication, justification, methode de selection ou commentaire
        - mots-cles courts, documentaires, nominaux, sans phrase complete
        - pas de resume
        - pas d'explication hors du JSON
        - pas de numerotation
        - pas de Markdown
        - les mots-cles generaux doivent nommer des categories larges utiles pour classer l'article
        - les mots-cles specialises doivent nommer des objets, lieux, groupes, pratiques, periodes ou notions plus precises de l'article
        - eviter qu'un meme mot-cle apparaisse dans les deux listes
        - preferer de vraies categories d'indexation plutot qu'une paraphrase du texte
        - privilegier: notions d'indexation, populations, lieux, periodes, objets sociaux, objets culturels, pratiques, institutions
        - eviter les mots vagues ou meta-discursifs: article, analyse, etude, recherche, texte, science, theme, contexte
        - eviter les noms secondaires et les disciplines techniques secondaires
        - si une expression est trop descriptive, reformuler vers le concept documentaire plus stable
        - dans "general_keywords", si une expression est trop precise, remonter au concept plus general mais encore utile pour l'indexation
        - dans "specialized_keywords", garder les termes precis seulement s'ils sont centraux pour comprendre l'article
        - produire des mots-cles qui pourraient figurer dans une base documentaire
        - langue des mots-cles: {language or "langue dominante du texte"}
        {controlled_vocabulary_block}

        TITRE: {title or ""}
        SOUS-TITRE: {subtitle or ""}

        TEXTE:
        {excerpt}
        """
    ).strip()
