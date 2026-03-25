# Organisation des fichiers et des donnees

## Vue simple du depot

Le depot est organise autour de quelques dossiers principaux :

- `openedition_scraper/`
- `files/`
- `statistiques/`
- `docs/`

## `openedition_scraper/`

Ce dossier contient le code metier.

On y trouve notamment :

- la configuration des revues
- le scraping
- la construction du dataset
- MongoDB
- Streamlit

## `files/`

Ce dossier contient les donnees produites.

Il est organise par revue :

- `files/terrain/`
- `files/cal/`
- `files/jsa/`

Chaque revue possede ses propres fichiers.

## Dans un dossier de revue

On retrouve en general :

- `journals_urls.json`
- `journals.json`
- `articles.json`
- `authors.json`
- `indexes/`
- `dataset/`

### `journals_urls.json`

Liste source des numeros a scraper.

### `journals.json`

Resultat brut du scraping des numeros.

### `articles.json`

Resultat brut du scraping des articles.

### `authors.json`

Liste des auteurs consolidee pendant le scraping.

### `indexes/`

Cache local des index OpenEdition reconstruits :

- `keywords.json`
- `themes.json`
- `places.json`

Selon la revue, tous ces fichiers ne sont pas forcement presents.
PS : Il y'a forcément des `keywords.json`.

### `dataset/`

Version structuree finale des donnees.

Exemples :

- `articles.json`
- `journals.json`
- `authors.json`
- `manifest.json`
- `keyword_stats.json`
- `indices/by_year.json`
- `indices/by_journal.json`
- `indices/by_author.json`

## `statistiques/`

Ce dossier contient le notebook d'analyse.

Il sert a produire :

- des tableaux
- des graphiques
- des comparaisons entre revues
- des constats utiles pour le projet BAHIA

## `docs/`

Ce dossier contient la documentation de fonctionnement du projet.

Il sert surtout a rendre le depot lisible par quelqu'un qui n'a pas suivi toutes les etapes de developpement.

## Pourquoi cette organisation est utile

Cette organisation permet de distinguer clairement :

- le code
- les donnees brutes
- les donnees structurees
- la documentation
- les analyses

Cela rend le projet plus simple a relire, a partager et a faire evoluer.
