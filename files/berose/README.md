# Données Bérose

Ce dossier est séparé des corpus OpenEdition déjà présents dans `files/terrain`, `files/cal` et `files/jsa`.

## Sortie principale

```text
files/berose/indexes/keywords.json
```

Ce fichier contient:

- les métadonnées du crawl;
- la liste agrégée des mots-clés Bérose;
- les articles Bérose parcourus;
- les mots-clés associés à chaque article.

## Commande

Test rapide:

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python -m openedition_scraper.berose.keywords --limit 20 --delay 1
```

Crawl complet, plus long:

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python -m openedition_scraper.berose.keywords --delay 1
```

Le délai d'une seconde respecte le `Crawl-delay: 1` indiqué dans `https://www.berose.fr/robots.txt`.

