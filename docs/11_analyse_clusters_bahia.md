# Analyse des clusters BAHIA

Ce document résume les premiers tests de clusterisation sur les mots-clés du corpus `terrain`.

L'objectif n'est pas de produire une vérité automatique, mais d'utiliser les clusters comme outil d'enquête documentaire: comprendre quels mots-clés sont bien ancrés dans le texte, lesquels sont trop génériques, lesquels sont éloignés, et comment les mots-clés humains se distinguent des suggestions Gemma.

## Données utilisées

Les clusters partent du fichier:

```text
files/terrain/resultats/bahia/diagnostic/terrain_bahia_diagnostic_keywords.csv
```

Chaque ligne correspond à:

```text
1 article × 1 mot-clé
```

Deux clusterisations ont été produites:

- mots-clés Gemma: `general` + `specialized`;
- mots-clés humains: `human`.

Les sorties sont disponibles ici:

```text
files/terrain/resultats/bahia/clustering/gemma/
files/terrain/resultats/bahia/clustering/human/
```

## Méthode

La méthode utilisée est volontairement simple et interprétable.

1. On sélectionne les lignes à analyser:
   - Gemma: `source = gemma`;
   - Humain: `source_category = human`.
2. On garde des variables numériques issues du diagnostic BAHIA:
   - `lexical_score`;
   - `structural_score_title`;
   - `structural_score_subtitle`;
   - `structural_score_abstract`;
   - `structural_score_introduction`;
   - `structural_score_conclusion`;
   - `structural_score_fulltext`;
   - `tfidf_similarity_score`;
   - `text_distance`;
   - `global_frequency`, transformé en `log_global_frequency`;
   - `is_generic_candidate`.
3. Les variables sont standardisées.
4. On teste plusieurs valeurs de `k` avec `KMeans`.
5. On compare les résultats avec le score de silhouette.
6. On interprète les clusters à partir de leur profil moyen et d'exemples concrets.

La clusterisation actuelle ne repose pas encore sur les embeddings: `embedding_similarity_score` est disponible dans les fichiers, mais vaut `0.0` tant que le diagnostic n'est pas relancé avec `sentence-transformers`.

## Résultats Gemma

Les mots-clés Gemma analysés sont les mots-clés `general` et `specialized`.

Nombre de lignes:

```text
8911 mots-clés Gemma
```

Le meilleur test actuel est:

```text
k = 8
silhouette = 0.3405
```

Lecture générale:

- le clustering Gemma sépare bien les mots-clés très éloignés du texte;
- il isole aussi les mots-clés généraux fréquents comme `Société`, `Culture`, `Patrimoine`;
- les mots-clés spécialisés se répartissent entre plusieurs profils: titre/résumé, texte intégral, profils mixtes;
- certains clusters sont directement utiles pour la validation éditoriale.

### Interprétation des clusters Gemma k=8

| Cluster | Profil | Lecture |
|---:|---|---|
| 0 | Proches du vocabulaire humain | Cluster très fiable: les mots-clés rejoignent souvent les formes humaines. |
| 1 | Éloignés du texte | Priorité de vérification: distance forte, faible ancrage structurel. |
| 2 | Profil mixte | Mots-clés souvent présents dans le texte intégral, mais moins dans les zones fortes. |
| 3 | Fortement ancrés résumé/conclusion | Bons candidats: forte présence dans des zones informatives. |
| 4 | Introduction et fulltext | Candidats plausibles, mais à vérifier selon la centralité réelle. |
| 5 | Sous-titre/résumé | Très bons candidats, souvent bien justifiés. |
| 6 | Titre | Mots-clés très fiables, fortement visibles. |
| 7 | Catégories générales fréquentes | Utiles pour classer, mais risqués pour une indexation précise. |

Conclusion Gemma:

- les clusters `0`, `5`, `6` sont les plus faciles à valider;
- le cluster `1` doit être relu en priorité;
- le cluster `7` doit être traité comme vocabulaire général, pas comme indexation fine;
- les clusters `2`, `3`, `4` demandent une lecture qualitative.

## Résultats sur les mots-clés humains

Les mots-clés humains proviennent du champ `source_keywords`.

Nombre de lignes:

```text
2385 mots-clés humains
```

Plusieurs valeurs de `k` ont été testées.

| k | Silhouette | Lecture |
|---:|---:|---|
| 3 | 0.2505 | Trop général: isole seulement distant, mixte, fortement ancré. |
| 4 | 0.2703 | Ajoute un petit cluster générique utile. |
| 5 | 0.3173 | Meilleur compromis: titre, résumé, générique, distant, mixte. |
| 6 | 0.3044 | Plus détaillé, mais commence à fragmenter les profils. |
| 7 | 0.3108 | Intéressant, mais moins lisible que k=5. |
| 8 | 0.3031 | Trop fragmenté pour une première interprétation. |

Le meilleur choix actuel est donc:

```text
k = 5
```

## Interprétation des clusters humains k=5

| Cluster | Lignes | Profil | Interprétation |
|---:|---:|---|---|
| 0 | 214 | Fortement ancré dans le titre | Mots-clés humains très centraux et faciles à justifier. |
| 1 | 487 | Éloigné du texte | Mots-clés humains à relire: ils peuvent être conceptuels, mais peu visibles dans le texte. |
| 2 | 1326 | Profil mixte | Grand groupe intermédiaire, souvent extractif mais moins fortement situé. |
| 3 | 50 | Générique ou très fréquent | Vocabulaire humain large: mémoire, patrimoine, histoire, culture. |
| 4 | 308 | Fortement ancré dans le résumé | Mots-clés humains très fiables pour l'indexation documentaire. |

### Cluster humain 0 - Ancré dans le titre

Ce cluster contient des mots-clés très visibles dans le titre.  
La distance moyenne au texte est très faible: `0.056`.

Exemples:

- `Diable`;
- `catastrophe`;
- `mort`;
- `poésie`;
- `sang`;
- `musique`.

Interprétation:

Ces mots-clés sont très faciles à défendre éditorialement. Ils correspondent souvent à des objets centraux de l'article.

### Cluster humain 1 - Éloigné du texte

Ce cluster contient `487` lignes.  
La distance moyenne est forte: `0.811`.  
Il contient environ `88.9%` de mots-clés classés `a_verifier`.

Exemples:

- `islam`;
- `USA`;
- `Abidjan`;
- `recyclage neuronal`;
- `empathie`.

Interprétation:

Ce cluster est le plus intéressant pour l'analyse BAHIA. Il montre que même les mots-clés humains peuvent être éloignés du texte selon nos métriques. Cela ne veut pas dire qu'ils sont faux: certains peuvent être conceptuels, disciplinaires ou éditoriaux. Mais ils doivent être relus pour comprendre la différence entre indexation documentaire et présence textuelle.

### Cluster humain 2 - Profil mixte

Ce cluster est le plus grand: `1326` lignes.  
Il contient beaucoup de mots-clés extractifs, mais moins fortement ancrés dans une zone précise.

Exemples:

- `rituel`;
- `corps`;
- `représentation`;
- `politique`;
- `émotion`;
- `violence`;
- `mort`;
- `identité`.

Interprétation:

Ce cluster correspond probablement au fonctionnement ordinaire de l'indexation humaine: les mots-clés sont pertinents, mais pas toujours placés dans le titre ou le résumé. Ils peuvent être présents dans le développement de l'article.

### Cluster humain 3 - Générique ou fréquent

Ce cluster est petit: `50` lignes.  
Il regroupe uniquement des candidats génériques.

Exemples:

- `mémoire`;
- `patrimoine`;
- `histoire`;
- `culture`;
- `anthropologie`;
- `philosophie`;
- `science`;
- `vie quotidienne`;
- `sociologie`.

Interprétation:

Ce cluster montre que le vocabulaire humain contient aussi des catégories larges. Ces mots-clés peuvent être utiles pour la découvrabilité, mais ils ne doivent pas être confondus avec des descripteurs précis.

### Cluster humain 4 - Ancré dans le résumé

Ce cluster contient `308` lignes.  
Il est fortement relié au résumé et au sous-titre.

Exemples:

- `Inde`;
- `musique`;
- `photographie`;
- `métier`;
- `danse`;
- `mensonge`;
- `travail`;
- `diplomatie`.

Interprétation:

Ce cluster est fiable. Il correspond à des mots-clés humains qui apparaissent dans des zones très informatives, donc utiles pour construire des règles de validation.

## Comparaison Gemma / Humain

La comparaison est importante: les clusters Gemma ne doivent pas être lus seuls.

Première différence:

- Gemma produit beaucoup de mots-clés généraux fréquents;
- les mots-clés humains ont aussi un cluster générique, mais beaucoup plus petit.

Deuxième différence:

- Gemma a un cluster très net de suggestions éloignées;
- les mots-clés humains ont aussi un cluster éloigné, mais il peut correspondre à une indexation plus conceptuelle.

Troisième différence:

- les bons clusters Gemma sont souvent très extractifs;
- les mots-clés humains peuvent être pertinents même quand ils sont moins visibles lexicalement.

Conclusion:

Le clustering ne doit pas servir à dire simplement "Gemma a raison" ou "l'humain a raison".  
Il sert à distinguer plusieurs régimes d'indexation:

- indexation extractive;
- indexation conceptuelle;
- indexation générique;
- indexation spécialisée;
- indexation douteuse ou à relire.

## Ce que ces clusters nous apprennent

1. La distance au texte est utile, mais elle ne suffit pas.
2. Les mots-clés humains peuvent aussi être éloignés du texte.
3. Les mots-clés généraux doivent être analysés séparément.
4. Les scores par zone sont plus utiles qu'un score structurel global.
5. Les clusters doivent être validés par lecture qualitative.

## Prochaine étape recommandée

La prochaine étape est de faire une annotation manuelle légère.

Prendre:

- 10 exemples du cluster Gemma `1`;
- 10 exemples du cluster Gemma `7`;
- 10 exemples du cluster humain `1`;
- 10 exemples du cluster humain `3`;
- 10 exemples des bons clusters humains `0` et `4`.

Pour chaque exemple, annoter:

```text
garder
corriger
fusionner
trop général
conceptuel mais utile
hors sujet
problème de score
```

Cette annotation permettra de savoir si les clusters correspondent vraiment à des décisions éditoriales.

## Fichiers produits

Clusters Gemma:

```text
files/terrain/resultats/bahia/clustering/gemma/
```

Clusters humains:

```text
files/terrain/resultats/bahia/clustering/human/
```

Fichiers principaux pour les mots-clés humains:

```text
human_model_selection.csv
human_keyword_clusters_k5.csv
human_cluster_profiles_k5.csv
human_cluster_examples_k5.csv
human_clustering_summary.json
```
