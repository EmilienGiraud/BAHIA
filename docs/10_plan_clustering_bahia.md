# Plan de test - Clustering des mots-clés BAHIA

Ce plan propose une manière progressive de tester la clusterisation des mots-clés sans aller trop vite.  
L'objectif n'est pas seulement de produire des groupes automatiques, mais de comprendre ce que ces groupes révèlent des pratiques d'indexation.

## Objectif

Tester plusieurs points de vue sur les mots-clés du corpus `terrain`:

- proximité lexicale entre formes;
- proximité documentaire avec les zones de l'article;
- proximité TF-IDF;
- proximité par embeddings;
- différence entre mots-clés humains, généraux et spécialisés;
- détection de familles de mots-clés à garder, fusionner, corriger ou discuter.

## Données de départ

La base de travail est le fichier:

```text
files/terrain/resultats/bahia/diagnostic/terrain_bahia_diagnostic_keywords.csv
```

Chaque ligne correspond à:

```text
1 article × 1 mot-clé
```

Les variables utiles sont:

- `keyword`;
- `normalized_keyword`;
- `source_category`: `human`, `general`, `specialized`;
- `keyword_type`: `extractif`, `reformulatif`, `theorique`, `strategique`, `a_verifier`;
- `lexical_score`;
- `structural_score_title`;
- `structural_score_subtitle`;
- `structural_score_abstract`;
- `structural_score_introduction`;
- `structural_score_conclusion`;
- `structural_score_fulltext`;
- `tfidf_similarity_score`;
- `embedding_similarity_score`;
- `text_distance`;
- `global_frequency`;
- `matched_human_keyword`;
- `controlled_match_type`;
- `controlled_similarity`.

## Point de vue 1 - Clustering lexical

But: repérer les variantes de surface.

Exemples:

- singulier/pluriel;
- accents ou graphies différentes;
- mots-clés presque identiques;
- doublons entre général et spécialisé.

Méthodes possibles:

- distance de Levenshtein ou RapidFuzz;
- regroupement par `normalized_keyword`;
- seuils de similarité: `85`, `90`, `95`.

Questions à poser:

- quels mots-clés doivent être fusionnés ?
- quelles variantes doivent rester distinctes ?
- le vocabulaire humain est-il plus stable que les sorties Gemma ?

## Point de vue 2 - Clustering documentaire par scores

But: regrouper les mots-clés selon leur comportement dans l'article.

Variables principales:

- `lexical_score`;
- scores structurels par zone;
- `tfidf_similarity_score`;
- `embedding_similarity_score`;
- `text_distance`;
- `global_frequency`.

Exemples de groupes attendus:

- mots-clés très présents dans le titre ou le résumé;
- mots-clés présents seulement dans le texte intégral;
- mots-clés proches lexicalement mais éloignés structurellement;
- mots-clés fréquents et génériques;
- mots-clés éloignés à vérifier.

Méthodes possibles:

- standardisation des scores;
- `KMeans` pour tester des groupes simples;
- `HDBSCAN` si disponible, pour laisser émerger des groupes sans choisir `k`;
- PCA ou UMAP pour visualiser les groupes.

Questions à poser:

- les mots-clés `a_verifier` forment-ils un groupe clair ?
- les mots-clés généraux se séparent-ils des spécialisés ?
- les mots-clés humains ont-ils un profil structurel différent ?

## Point de vue 3 - Clustering sémantique par embeddings

But: regrouper les mots-clés selon leur proximité conceptuelle.

Cette étape nécessite un modèle d'embeddings, par exemple:

```text
paraphrase-multilingual-MiniLM-L12-v2
```

Ce modèle est proche de l'usage KeyBERT: il produit des représentations vectorielles de textes courts.

Variables possibles:

- embedding du mot-clé seul;
- embedding du mot-clé avec le titre;
- embedding du mot-clé avec le résumé;
- moyenne des embeddings pour un même `normalized_keyword`.

Questions à poser:

- quels concepts documentaires se regroupent naturellement ?
- les mots-clés généraux absorbent-ils trop de mots-clés spécialisés ?
- certains mots-clés humains sont-ils isolés ?
- les suggestions Gemma créent-elles des familles absentes du vocabulaire humain ?

## Point de vue 4 - Clustering par désaccord humain/Gemma

But: comprendre où Gemma et l'indexation humaine divergent.

Groupes à tester:

- mots-clés humains jamais retrouvés par Gemma;
- mots-clés Gemma alignés avec le vocabulaire humain;
- mots-clés Gemma fréquents mais absents du vocabulaire humain;
- mots-clés spécialisés proches du texte mais non humains;
- mots-clés généraux très fréquents.

Questions à poser:

- Gemma enrichit-il l'indexation ou répète-t-il seulement le vocabulaire existant ?
- quels mots-clés proposés par Gemma pourraient devenir de nouveaux termes contrôlés ?
- quels mots-clés humains semblent peu justifiés par le texte ?

## Point de vue 5 - Clustering pour validation éditoriale

But: produire des groupes directement utiles pour la relecture.

Groupes pratiques:

- `à garder`: distance faible, bon score structurel;
- `à vérifier`: distance forte, faible TF-IDF, faible embedding;
- `à fusionner`: variantes lexicales ou doublons;
- `trop général`: fréquence élevée, source `general`, faible ancrage;
- `bon candidat`: source `specialized`, proche du texte, absent du vocabulaire humain.

Questions à poser:

- quels groupes doivent être relus en premier ?
- quels groupes peuvent être validés rapidement ?
- quels groupes demandent une décision documentaire ?

## Protocole de test recommandé

1. Ne pas commencer par tout le dataset.
2. Construire un échantillon de `100` articles avec Gemma V6.
3. Générer le diagnostic BAHIA avec les nouveaux scores.
4. Tester un premier clustering uniquement avec les scores numériques.
5. Visualiser les groupes en PCA ou UMAP.
6. Lire manuellement `10` exemples par groupe.
7. Noter si chaque groupe a un sens documentaire.
8. Ajouter ensuite les embeddings.
9. Comparer les clusters sans embeddings et avec embeddings.
10. Décider quels groupes sont utiles dans Streamlit.

## Commandes de départ

Diagnostic sans embeddings, rapide et reproductible:

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python -m openedition_scraper.bahia.main \
  --review terrain \
  --semantic-backend tfidf \
  --embedding-backend none
```

Diagnostic limité à `100` articles:

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python -m openedition_scraper.bahia.main \
  --review terrain \
  --semantic-backend tfidf \
  --embedding-backend none \
  --limit 100 \
  --output-dir files/terrain/resultats/archive/bahia_test_100
```

Diagnostic avec embeddings, à lancer seulement après installation des dépendances NLP:

```bash
UV_CACHE_DIR=/tmp/uv-cache uv sync --extra nlp

UV_CACHE_DIR=/tmp/uv-cache uv run python -m openedition_scraper.bahia.main \
  --review terrain \
  --semantic-backend tfidf \
  --embedding-backend sentence-transformers \
  --embedding-model paraphrase-multilingual-MiniLM-L12-v2 \
  --limit 100 \
  --output-dir files/terrain/resultats/archive/bahia_embeddings_test_100
```

Cette dernière commande calcule `embedding_similarity_score`.  
Elle peut être plus lente, donc elle doit être validée sur `100` articles avant un lancement complet.

## Première expérience simple

Variables à utiliser:

```text
lexical_score
structural_score_title
structural_score_subtitle
structural_score_abstract
structural_score_introduction
structural_score_conclusion
structural_score_fulltext
tfidf_similarity_score
embedding_similarity_score
text_distance
global_frequency
```

Méthode:

- filtrer les mots-clés Gemma;
- standardiser les scores;
- tester `KMeans` avec `k = 4`, `5`, `6`;
- comparer les groupes avec `source_category` et `keyword_type`;
- regarder les mots-clés les plus fréquents par cluster.

## Critères de réussite

Le clustering est utile seulement si les groupes sont interprétables.

Un bon cluster doit permettre de dire:

- ce que le groupe représente;
- quels mots-clés il contient;
- quel risque documentaire il signale;
- quelle action éditoriale il suggère.

Si un cluster est statistiquement propre mais impossible à interpréter, il ne doit pas être utilisé tel quel.

## Sortie attendue

À la fin de cette phase, on doit obtenir:

- un fichier avec les clusters par mot-clé;
- une synthèse des profils de clusters;
- quelques exemples lisibles par cluster;
- une décision sur les clusters à intégrer dans Streamlit.
