# Plan de travail BAHIA - Diagnostic des mots-clés

Ce plan organise le travail technique des deux prochaines semaines autour du projet BAHIA.  
L'objectif n'est plus seulement d'extraire automatiquement des mots-clés, mais de construire un outil de diagnostic des pratiques d'indexation: repérer les doublons, les variantes, les mots-clés trop génériques, les mots-clés éloignés du texte et les écarts entre indexation humaine et suggestions produites par LLM.

Le corpus pilote reste `terrain`, car il dispose déjà d'un dataset structuré et de résultats complets avec Gemma 4 V5.

## Définitions utiles

- **Mot-clé humain**: mot-clé présent dans les données OpenEdition, via le champ `source_keywords`.
- **Mot-clé suggéré**: mot-clé produit automatiquement par Gemma 4 V5.
- **Mot-clé général**: catégorie large proposée par Gemma pour situer l'article dans un champ ou un thème.
- **Mot-clé spécialisé**: terme plus précis lié à un objet, un lieu, une population, une période, une pratique ou une notion centrale de l'article.
- **Doublon exact**: répétition d'un même mot-clé après normalisation simple, par exemple casse, accents ou espaces.
- **Variante lexicale**: forme proche d'un même concept, par exemple singulier/pluriel, graphie différente ou variation orthographique.
- **Doublon conceptuel**: termes différents mais proches sémantiquement, pouvant renvoyer au même objet documentaire.
- **Distance au texte**: mesure de l'écart entre un mot-clé et les zones informatives de l'article.
- **Vocabulaire contrôlé**: ensemble de mots-clés de référence construit à partir des mots-clés humains du corpus, utilisé pour rapprocher les sorties LLM des formes documentaires déjà existantes.

## Objectif des deux prochaines semaines

Le travail doit produire un prototype de diagnostic centré sur le corpus `terrain`.

Les objectifs principaux sont:

- exploiter le résultat Gemma 4 V5 général/spécialisé;
- comparer mots-clés humains, mots-clés généraux et mots-clés spécialisés;
- repérer les doublons, variantes et incohérences terminologiques;
- identifier les mots-clés trop génériques ou trop éloignés du texte;
- préparer une future extension vers des thésaurus externes comme Rameau, Bérose, Unesco, GeoEthno ou ISTEX;
- rendre les résultats consultables dans Streamlit sans dépendre de MongoDB.

## Semaine 1 - Diagnostic

La première semaine doit construire la base d'analyse.

Travaux à réaliser:

- lire le dataset `files/terrain/dataset/articles.json`;
- lire le résultat `files/terrain/resultats/llm/terrain_llm_gemma4_v5_general_specialized_best_8p_20k_full_dataset.json`;
- produire une table `article × mot-clé`;
- distinguer clairement trois sources:
  - mots-clés humains;
  - mots-clés Gemma généraux;
  - mots-clés Gemma spécialisés;
- normaliser les formes pour faciliter les comparaisons;
- détecter les doublons exacts;
- détecter les variantes lexicales simples;
- repérer les doublons entre mots-clés généraux et spécialisés;
- lister les mots-clés humains jamais retrouvés par Gemma;
- lister les mots-clés Gemma fréquents mais absents du vocabulaire humain;
- produire des fichiers de synthèse exploitables.

Sorties attendues:

- un fichier détaillé article par article;
- un fichier de synthèse des problèmes d'indexation;
- un top des doublons et variantes à vérifier éditorialement.

## Semaine 2 - Scores et visualisation

La deuxième semaine doit enrichir le diagnostic avec des scores et une visualisation claire.

Travaux à réaliser:

- calculer une proximité lexicale entre mot-clé et article;
- calculer une proximité structurelle selon les zones informatives:
  - titre;
  - sous-titre;
  - résumé;
  - introduction;
  - conclusion;
  - texte intégral; 
- calculer une proximité sémantique avec des embeddings multilingues légers;
- classer les mots-clés selon une typologie simple:
  - extractif;
  - reformulatif;
  - théorique;
  - stratégique;
  - à vérifier;
- ajouter une section Streamlit `Diagnostic BAHIA`;
- afficher les doublons, variantes et mots-clés éloignés du texte;
- permettre une validation éditoriale rapide depuis un tableau filtrable.

La visualisation doit rester pratique: elle doit aider à décider quels mots-clés garder, corriger, fusionner ou discuter.

## Interprétation stabilisée des scores

Cette section fixe la lecture des scores produits par le diagnostic BAHIA.  
L'objectif est que les résultats soient interprétables sans relire le code.

### Unité d'analyse

Le diagnostic travaille sur une table `article × mot-clé`.

Chaque ligne correspond à un mot-clé associé à un article, avec une source:

- `human`: mot-clé humain présent dans les données OpenEdition;
- `general`: mot-clé général proposé par Gemma 4 V5;
- `specialized`: mot-clé spécialisé proposé par Gemma 4 V5.

Les scores sont compris entre `0` et `1`.

- `0` indique une absence de proximité mesurable;
- `1` indique une proximité maximale;
- les valeurs intermédiaires servent à prioriser les vérifications éditoriales.

### Constantes utilisées

Les zones du texte n'ont pas toutes la même importance documentaire.  
Le diagnostic applique donc un poids différent selon la zone où le mot-clé est retrouvé.

| Zone | Poids | Interprétation |
|---|---:|---|
| `title` | `1.00` | Signal documentaire très fort |
| `subtitle` | `0.90` | Signal presque aussi fort que le titre |
| `abstract` | `0.90` | Signal important car le résumé synthétise l'article |
| `introduction` | `0.75` | Signal fort mais moins condensé |
| `conclusion` | `0.75` | Signal fort pour les notions récapitulatives |
| `fulltext` | `0.45` | Signal plus faible car le terme peut être ponctuel |

Le seuil principal de vérification est:

```text
distant_threshold = 0.70
```

Si `text_distance >= 0.70`, le mot-clé est considéré comme éloigné du texte et doit être vérifié.

Le diagnostic identifie aussi des mots-clés potentiellement génériques, par exemple:

```text
anthropologie, culture, histoire, mémoire, patrimoine,
philosophie, recherche, science, sciences humaines,
société, sociologie, vie quotidienne
```

Ces mots-clés ne sont pas forcément faux, mais ils doivent être lus comme des catégories larges plutôt que comme des descripteurs précis.

### Score lexical

Le `lexical_score` mesure si le mot-clé apparaît directement dans le texte.

Le calcul est fait séparément dans chaque zone:

```text
si le mot-clé exact apparaît:
    score de la zone = 1.0
sinon:
    score de la zone = proportion des mots du mot-clé retrouvés × 0.6
```

Le `lexical_score` final est le meilleur score obtenu parmi toutes les zones.

Exemple:

```text
mot-clé = "archives coloniales"
texte = "les archives coloniales structurent l'enquête"
lexical_score = 1.0
```

Si seul un mot sur deux est retrouvé, le score est partiel et reste inférieur à `1`.

Lecture:

- score proche de `1`: le mot-clé est explicitement présent;
- score autour de `0.6`: les mots du mot-clé sont présents, mais pas comme expression exacte;
- score proche de `0`: le mot-clé est absent ou très éloigné lexicalement.

### Scores structurels par zone

Le diagnostic ne doit pas seulement produire un score structurel global.  
Il produit aussi un score par zone, afin de voir précisément où le mot-clé est justifié.

Formule:

```text
structural_score_zone = lexical_score_de_la_zone × poids_de_la_zone
```

Colonnes produites:

```text
structural_score_title
structural_score_subtitle
structural_score_abstract
structural_score_introduction
structural_score_conclusion
structural_score_fulltext
```

Exemples:

```text
mot-clé exact dans le titre:
1.0 × 1.00 = 1.00

mot-clé exact dans le résumé:
1.0 × 0.90 = 0.90

mot-clé exact seulement dans le texte intégral:
1.0 × 0.45 = 0.45
```

Lecture:

- score élevé dans `title` ou `abstract`: mot-clé très central;
- score élevé seulement dans `fulltext`: mot-clé présent, mais possiblement secondaire;
- scores faibles partout: mot-clé peu justifié par le texte.

Le champ `structural_score` peut rester comme résumé technique du meilleur score structurel, mais l'analyse doit privilégier les colonnes détaillées par zone.

### Score de similarité TF-IDF

Le champ `tfidf_similarity_score` remplace l'ancien nom `semantic_score`.

Il mesure une proximité souple entre le mot-clé et le texte avec des n-grammes de caractères de taille `3` à `5`.

Ce score permet de repérer des proximités qui ne sont pas toujours des correspondances exactes.  
Cependant, il reste plus lexical qu'un vrai score conceptuel.

Lecture:

- score élevé: le mot-clé est proche d'une zone du texte;
- score moyen: le mot-clé partage des formes ou fragments avec le texte;
- score faible: le mot-clé est peu justifié par le texte.

L'ancien champ `semantic_score` peut rester présent pour compatibilité, mais il doit être lu comme un alias de `tfidf_similarity_score`.

### Score embeddings

Le champ `embedding_similarity_score` mesure une proximité conceptuelle avec des embeddings multilingues.

Il doit être activé avec un backend `sentence-transformers`, proche de l'usage KeyBERT.  
Le modèle recommandé pour commencer est:

```text
paraphrase-multilingual-MiniLM-L12-v2
```

Lecture:

- score élevé: le mot-clé est proche du sens de l'article, même sans reprise exacte;
- score moyen: le mot-clé est conceptuellement plausible;
- score faible: le mot-clé est peu relié au contenu.

Ce score est plus coûteux à calculer que le TF-IDF.  
Il doit donc d'abord être testé sur `100` articles avant d'être lancé sur tout le corpus.

### Distance au texte

La `text_distance` mesure le risque qu'un mot-clé soit éloigné du contenu réel de l'article.

Formule:

```text
text_distance = 1 - max(structural_score, tfidf_similarity_score, embedding_similarity_score)
```

Le diagnostic garde le meilleur signal entre:

- la présence dans une zone importante;
- la proximité TF-IDF;
- la proximité par embeddings si elle est disponible.

Exemple proche du texte:

```text
structural_score = 0.90
tfidf_similarity_score = 0.20
embedding_similarity_score = 0.10
text_distance = 1 - max(0.90, 0.20, 0.10)
text_distance = 0.10
```

Exemple éloigné du texte:

```text
structural_score = 0.10
tfidf_similarity_score = 0.05
embedding_similarity_score = 0.00
text_distance = 1 - max(0.10, 0.05, 0.00)
text_distance = 0.90
```

Lecture:

- `0.00` à `0.30`: mot-clé bien ancré dans le texte;
- `0.30` à `0.70`: mot-clé plausible, à interpréter selon son rôle documentaire;
- `0.70` à `1.00`: mot-clé éloigné, à vérifier en priorité.

### Typologie des mots-clés

Le diagnostic classe chaque mot-clé dans une typologie simple.

- `extractif`: mot-clé très présent dans le texte ou dans une zone forte.
- `reformulatif`: mot-clé proche du texte sans être forcément exact.
- `theorique`: mot-clé général qui donne un cadre conceptuel large.
- `strategique`: mot-clé utile pour l'indexation car il rejoint un vocabulaire contrôlé ou une forme fréquente.
- `a_verifier`: mot-clé éloigné du texte ou insuffisamment justifié.

Cette typologie ne remplace pas une décision éditoriale.  
Elle sert à organiser les vérifications.

### Interprétation des résultats actuels

Les moyennes actuelles sur `terrain` sont:

| Source | Score lexical | Score structurel agrégé | Similarité TF-IDF | Distance au texte |
|---|---:|---:|---:|---:|
| `general` | `0.731` | `0.469` | `0.148` | `0.515` |
| `human` | `0.832` | `0.596` | `0.206` | `0.394` |
| `specialized` | `0.836` | `0.569` | `0.197` | `0.421` |

Les mots-clés humains restent les plus équilibrés: ils sont bien ancrés dans le texte et ont la distance moyenne la plus faible.

Les mots-clés spécialisés proposés par Gemma sont très proches lexicalement des articles.  
Ils sont donc utiles pour l'aide à l'indexation, mais certains doivent être vérifiés car leur position structurelle est un peu moins forte que celle des mots-clés humains.

Les mots-clés généraux sont plus éloignés du texte.  
Cela ne signifie pas qu'ils sont inutiles: ils peuvent aider à situer l'article dans un champ large. En revanche, ils sont plus risqués pour une indexation précise et doivent être contrôlés.

Conclusion provisoire:

- les mots-clés `specialized` sont les plus intéressants pour enrichir l'indexation;
- les mots-clés `general` doivent être utilisés comme catégories larges;
- les mots-clés avec `text_distance >= 0.70` doivent être relus en priorité;
- le score TF-IDF doit être comparé avec le score embeddings pour améliorer le diagnostic conceptuel.

## Préparation aux thésaurus externes

L'intégration réelle de référentiels externes n'est pas prévue dans ces deux semaines.  
En revanche, les sorties doivent préparer cette évolution avec des champs réservés:

- `external_vocab_matches`;
- `external_source`;
- `external_concept_id`;
- `external_alignment_status`.

Cette structure permettra ensuite de tester un alignement vers des ressources comme Rameau, Bérose, Unesco, GeoEthno ou ISTEX.

## Critères de réussite

Le travail sera considéré comme réussi si:

- le pipeline est reproductible par une commande documentée;
- aucun nouvel appel LLM n'est nécessaire;
- les mots-clés humains, généraux et spécialisés sont séparés clairement;
- les doublons et variantes sont détectés;
- les scores sont lisibles et compris entre `0` et `1`;
- la sortie peut servir de base à une validation éditoriale;
- le prototype reste transférable à d'autres revues après validation sur `terrain`.

## Résultat attendu

À la fin des deux semaines, le projet doit disposer d'un premier outil de diagnostic BAHIA.  
Cet outil doit montrer que les mots-clés ne sont pas seulement des résumés du texte, mais aussi des choix d'indexation, de normalisation, de positionnement disciplinaire et de découvrabilité.
