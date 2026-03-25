# Fonctionnement du scraping

## Ce que le scraping fait

Le scraping recupere deux types d'informations :

- les metadonnees des numeros
- les metadonnees des articles

Ensuite, une deuxieme etape reconstruit les index de la revue pour rattacher les mots-cles aux articles.

Autrement dit, le projet ne se contente pas de lire les pages d'articles. Il va aussi chercher les pages d'index de la revue pour retrouver les mots-cles, les themes et les lieux quand ils existent.

## Etape 1 : la liste des numeros

Chaque revue commence avec un fichier `journals_urls.json`.

Ce fichier contient les URL des numeros a scraper.

Exemple de role :

- pour `terrain`, il contient la liste des numeros de la revue
- pour `cal`, meme principe
- pour `jsa`, idem, mais avec une revue plus ancienne et plus heterogene

Le scraping ne decouvre pas les numeros "par magie" a chaque lancement. Il part de cette liste source.

## Etape 2 : le scraping des numeros

Le script de scraping lit les URL de numeros et va chercher, pour chaque numero :

- son identifiant
- son titre
- sa date
- son numero
- son introduction
- sa direction ou ses responsables quand disponibles
- la liste des articles presentes dans le numero

Le resultat est stocke dans `journals.json`.

## Etape 3 : le scraping des articles

A partir des articles listes dans les numeros, le projet visite chaque page d'article et extrait :

- le titre
- le sous-titre
- la langue
- la categorie
- les pages
- la licence
- les resumes
- les auteurs
- le lien vers le numero

Le resultat est stocke dans `articles.json`.

## Etape 4 : la gestion des auteurs

Pendant le scraping, les auteurs sont centralises dans un registre interne.

L'idee est simple :

- si un meme auteur reapparait plusieurs fois, on evite de le recreer a chaque article
- on lui attribue un identifiant stable a l'echelle de la revue

Le resultat est stocke dans `authors.json`.

## Etape 5 : la reconstruction des index

Cette partie est importante.

Les mots-cles sont recuperes depuis les index proposes sur le site de la revue.

Le script `dataset_builder.py` :

1. charge les donnees brutes deja scrapees
2. visite les pages d'index OpenEdition de la revue
3. recupere les termes d'index
4. pour chaque terme, recupere la liste des articles associes
5. reconstruit un index inverse article -> liste de termes

Selon la revue, on peut avoir :

- `keyword`
- `theme`
- `place`

## Etape 6 : construction du dataset final

Une fois les index reconstruits, le projet cree des objets propres :

- `dataset/articles.json`
- `dataset/journals.json`
- `dataset/authors.json`
- `dataset/manifest.json`
- `dataset/keyword_stats.json`
- `dataset/indices/by_year.json`
- `dataset/indices/by_journal.json`
- `dataset/indices/by_author.json`

Chaque article du dataset contient par exemple :

- `review_slug`
- `review_name`
- `article_id`
- `title`
- `authors`
- `journal`
- `source_keywords`
- `source_themes`
- `source_places`

## Pourquoi le projet est en deux temps

Le fait de separer :

- le scraping brut
- la construction du dataset

permet plusieurs choses :

- relancer le dataset sans rescraper tout le site
- travailler sur les index independamment
- garder une trace du brut
- reserver MongoDB au dataset final, qui est la version propre et exploitable

## Robustesse du scraping

Le projet prevoit aussi quelques mecanismes pratiques :

- gestion de session HTTP
- retries sur certaines erreurs reseau ou erreurs serveur
- cache local des index une fois telecharges
- lancement avec un nombre de workers pour accelerer les fetchs d'index

Le but est d'avoir un scraper assez stable pour enchainer plusieurs revues sur la meme plateforme.
