# MongoDB

## Pourquoi MongoDB a ete ajoute

Au depart, tout etait stocke en JSON.

Ce choix est pratique pour demarrer, mais il devient vite limite quand on veut :

- interroger rapidement les articles
- croiser les mots-cles entre revues
- alimenter une interface comme Streamlit
- eviter de recharger de gros fichiers en permanence

## Ce que MongoDB stocke

Le projet ne stocke pas une seule collection "fourre-tout".

Il separe plusieurs types d'objets :

- `reviews`
- `dataset_journals`
- `dataset_articles`
- `dataset_authors`
- `review_terms`
- `dataset_article_indices`
- `dataset_manifests`
- `dataset_keyword_stats`

## La logique de cette separation

### Les collections `dataset_*`

Elles contiennent la version structuree et exploitable.

Par exemple, `dataset_articles` est la collection la plus utile pour :

- compter les articles
- filtrer par revue
- filtrer par annee
- chercher les articles associes a un mot-cle

### La collection `review_terms`

Elle stocke les termes d'index reconstruits depuis les pages d'index de la revue.

Elle est utile pour garder une trace de :

- quel terme existe dans quelle revue
- son type (`keyword`, `theme`, `place`)
- les articles associes

## Comment l'ecriture est faite

L'ecriture Mongo est centralisee dans `openedition_scraper/db/mongo.py`.

Le projet utilise des `upserts`, c'est-a-dire :

- si le document existe deja, on le remplace
- sinon, on le cree

Ce choix permet de relancer les imports ou les builds sans dupliquer les donnees.

## Ce que Mongo apporte concretement

Grace a MongoDB, le projet peut :

- lancer des recherches rapides sur les mots-cles
- servir directement les donnees a Streamlit
- filtrer par revue, annee, auteur ou mot-cle
- preparer des comparaisons entre revues

## Index Mongo

Le projet cree aussi des index Mongo pour accelerer les recherches et eviter les doublons.

Par exemple :

- une revue est unique par `slug`
- un article dataset est unique par `review_slug + article_id`
- un auteur dataset est unique par `review_slug + author_id`

Des index supplementaires existent aussi sur :

- l'annee du numero
- `source_keywords`
- `source_places`
- `source_themes`

## Installation locale

La base est prevue pour etre lancee en local avec Docker.

Exemple :

```bash
docker compose up -d mongodb
uv run openedition-mongo-init
```

Ensuite, les scripts peuvent ecrire :

- le brut en JSON
- le dataset en JSON
- le dataset en MongoDB
- le dataset a la fois en JSON et en MongoDB

## Ce que cela change dans le projet

MongoDB n'a pas remplace les fichiers JSON. Il s'ajoute comme un vrai stockage de travail.

Cela permet de garder :

- des fichiers lisibles et partageables pour le brut et pour le dataset
- une base interrogeable pour l'exploration

MongoDB ne stocke donc plus le brut. Il stocke uniquement les donnees structurees utiles pour l'exploration.
