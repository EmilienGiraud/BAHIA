# Architecture des résultats `terrain`

Ce dossier conserve tous les résultats du projet dans le dépôt Git, y compris les archives d'expérimentation.

## Organisation

- `selected/`: résultats de référence utilisés dans Streamlit et dans les comparaisons principales.
- `archive/`: anciens essais, tests locaux, variantes de prompts et résultats conservés pour traçabilité.
- `bahia/`: sorties du diagnostic BAHIA, clusterisation et graphes d'analyse documentaire.

## Détail

```text
selected/
  nlp/
    simple/      Résultat simple de référence.
    tfidf/       Résultats TF-IDF de référence.
    keybert/     Résultat KeyBERT de référence.
  llm/
    context_tests/  Tests comparatifs de contexte Gemma 4 sur 100 articles.
    *.json          Runs Gemma 4 principaux sur le corpus complet ou l'échantillon V6.

archive/
  nlp/          Anciens résultats NLP conservés.
  llm/          Anciens essais Gemma 3, Gemma 4, smoke tests et variantes historiques.

bahia/
  diagnostic/      Table article x mot-clé et synthèses de diagnostic.
  interpretation/  Fichiers CSV lisibles pour interpréter les scores.
  clustering/
    gemma/         Clusterisation des mots-clés Gemma.
    human/         Clusterisation des mots-clés humains.
  graphs/
    cooccurrence/      Graphes de cooccurrence exportables dans Gephi.
    kmeans_distance/   Graphes basés sur la distance aux clusters KMeans.
```

## Règle de nommage

- Les fichiers actifs utilisent des noms courts et explicites: méthode, contexte, taille, périmètre.
- Les anciens essais gardent leur identifiant historique dans `archive/`.
- Les sorties BAHIA sont rangées par usage: diagnostic, interprétation, clustering, graphes.

## Git

Ces fichiers sont volontairement conservés dans l'arborescence du projet.  
Pour enregistrer le rangement dans Git, utiliser:

```bash
git add -A files/terrain/resultats openedition_scraper docs
```

