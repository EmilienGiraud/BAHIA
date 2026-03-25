# OpenEdition Scraper

## Documentation

Une documentation plus pedagogique est disponible dans [docs/README.md](./docs/README.md).

Elle explique notamment :

- la vue d'ensemble du projet
- le fonctionnement du scraping
- les revues supportees
- l'usage de MongoDB
- l'integration de `uv`
- l'organisation des fichiers et des donnees

## Architecture

La logique metier est maintenant dans le package `openedition_scraper/`.

### Structure code

- `openedition_scraper/reviews.py`
  Configuration des revues, chemins de sortie et slugs supportes.
- `openedition_scraper/authors.py`
  Registre des auteurs et attribution des IDs.
- `openedition_scraper/html_utils.py`
  Nettoyage HTML et helpers d'extraction de texte/IDs.
- `openedition_scraper/http_client.py`
  Session HTTP, headers et contournement Anubis.
- `openedition_scraper/extractors.py`
  Extraction des metadonnees de numero et d'article.
- `openedition_scraper/scrape.py`
  Pipeline de scraping brut d'une revue.
- `openedition_scraper/dataset_builder.py`
  Reconstruction des index et construction du dataset final.

## Environnement Python

Le depot utilise maintenant `uv` pour gerer les dependances Python.

Installation minimale :

```bash
uv sync
```

Avec les dependances du notebook statistique :

```bash
uv sync --extra stats
```

Avec l'application Streamlit :

```bash
uv sync --extra app
```

Les commandes ci-dessous peuvent etre lancees avec `uv run ...`.

## Commandes

Scraper une revue :

```bash
uv run openedition-scrape --review terrain
uv run openedition-scrape --review cal
uv run openedition-scrape --review jsa
```

Construire le dataset :

```bash
uv run openedition-build-dataset --review terrain --workers 6
uv run openedition-build-dataset --review cal --workers 6
uv run openedition-build-dataset --review jsa --workers 6
uv run openedition-build-dataset --review terrain --workers 6 --output mongo
uv run openedition-build-dataset --review cal --workers 6 --output both
```

Rejouer la structuration avec les index deja en cache :

```bash
uv run openedition-build-dataset --review terrain --skip-index-fetch
uv run openedition-build-dataset --review cal --skip-index-fetch
uv run openedition-build-dataset --review jsa --skip-index-fetch
```

## Organisation des donnees

Chaque revue ecrit dans son propre dossier :

- `files/terrain/`
- `files/cal/`
- `files/jsa/`

Dans chaque dossier :

- `journals_urls.json`
- `journals.json`
- `articles.json`
- `authors.json`
- `indexes/`
- `dataset/`

## MongoDB

Le repo ecrit les donnees brutes en JSON. MongoDB est utilise pour le dataset structure.

### Installation locale

```bash
docker compose up -d mongodb
uv sync
uv run openedition-mongo-init
```

Puis cree `.env` a la main avec :

```bash
MONGODB_URI=mongodb://root:rootpassword@localhost:27017
MONGODB_DB_NAME=openedition_scraper
MONGO_INITDB_ROOT_USERNAME=root
MONGO_INITDB_ROOT_PASSWORD=rootpassword
```

### Variables d'environnement

- `MONGODB_URI`
- `MONGODB_DB_NAME`
- `MONGO_INITDB_ROOT_USERNAME`
- `MONGO_INITDB_ROOT_PASSWORD`

### Commandes utiles

Importer des donnees deja presentes en fichiers JSON :

```bash
uv run openedition-mongo-import --review terrain
uv run openedition-mongo-import --review cal
uv run openedition-mongo-import --review jsa
```

Ecrire directement dans Mongo pendant la construction du dataset :

```bash
uv run openedition-build-dataset --review terrain --workers 6 --output mongo
uv run openedition-build-dataset --review cal --workers 6 --output both
uv run openedition-build-dataset --review jsa --workers 6 --output both
```

## Streamlit

L'application Streamlit lit directement les collections MongoDB et permet :

- de rechercher un mot-cle en le tapant
- d'afficher le nombre d'articles associes
- de voir les mots-cles les plus utilises
- de filtrer par revue
- de comparer les top mots-cles par revue

Lancement :

```bash
uv sync --extra app
uv run openedition-streamlit
```

### Collections creees

- `reviews`
- `dataset_journals`
- `dataset_articles`
- `dataset_authors`
- `review_terms`
- `dataset_article_indices`
- `dataset_manifests`
- `dataset_keyword_stats`

## Schema dataset

Chaque article dans `files/<slug>/dataset/articles.json` contient notamment :

- `review_slug`
- `review_name`
- `article_id`
- `title`, `subtitle`, `category`, `pages`, `lang`
- `authors`
- `journal`
- `abstracts`
- `source_keywords`, `source_themes`, `source_places`

## Notes

- `terrain` expose `keyword`, `theme` et `place`.
- `cal` expose `keyword` et `place`.
- `jsa` expose `keyword`, `theme` et `place`.
