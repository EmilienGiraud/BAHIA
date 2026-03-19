# OpenEdition Scraper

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

### Wrappers racine

Ces fichiers existent encore pour garder les commandes historiques simples :

- `main.py`
- `build_dataset.py`
- `review_config.py`
- `authorsManager.py`

Ils ne portent plus la logique principale.

## Commandes

Scraper une revue :

```bash
python main.py --review terrain
python main.py --review cal
python main.py --review jsa
python main.py --review terrain --output mongo
python main.py --review cal --output both
```

Construire le dataset :

```bash
python build_dataset.py --review terrain --workers 6
python build_dataset.py --review cal --workers 6
python build_dataset.py --review jsa --workers 6
python build_dataset.py --review terrain --workers 6 --output mongo
python build_dataset.py --review cal --workers 6 --output both
```

Rejouer la structuration avec les index deja en cache :

```bash
python build_dataset.py --review terrain --skip-index-fetch
python build_dataset.py --review cal --skip-index-fetch
python build_dataset.py --review jsa --skip-index-fetch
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

Le repo peut maintenant ecrire soit en JSON, soit en MongoDB, soit dans les deux.

### Installation locale

```bash
cp .env.example .env
docker compose up -d mongodb
pip install -r requirements.txt
python mongo_init.py
```

### Variables d'environnement

- `MONGODB_URI`
- `MONGODB_DB_NAME`
- `MONGO_INITDB_ROOT_USERNAME`
- `MONGO_INITDB_ROOT_PASSWORD`

### Commandes utiles

Importer des donnees deja presentes en fichiers JSON :

```bash
python mongo_import.py --review terrain --kind all
python mongo_import.py --review cal --kind all
python mongo_import.py --review jsa --kind all
```

Ecrire directement dans Mongo pendant le scraping :

```bash
python main.py --review terrain --output mongo
python main.py --review cal --output both
python main.py --review jsa --output both
```

Ecrire directement dans Mongo pendant la construction du dataset :

```bash
python build_dataset.py --review terrain --workers 6 --output mongo
python build_dataset.py --review cal --workers 6 --output both
python build_dataset.py --review jsa --workers 6 --output both
```

### Collections creees

- `reviews`
- `raw_journals`
- `raw_articles`
- `raw_authors`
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
