# Revues supportees

## Pourquoi plusieurs revues

Le projet a d'abord ete fait pour `Terrain`, puis etendu a d'autres revues de la meme plateforme OpenEdition.

L'enjeu etait de verifier si la methode se generalise facilement.

La reponse est globalement oui : la plateforme est suffisamment homogene pour reutiliser la meme architecture, avec une configuration propre a chaque revue.

## Comment une revue est decrite

Chaque revue est definie dans `openedition_scraper/reviews.py`.

Une revue est decrite avec :

- un `slug`
- un nom lisible
- une URL de base
- la liste des index disponibles

Cette configuration sert ensuite partout :

- pour savoir ou scraper
- pour savoir ou ecrire les fichiers
- pour savoir quels index reconstruire

## Revue 1 : Terrain

- slug : `terrain`
- nom : `Terrain. Anthropologie & sciences humaines`
- URL de base : `https://journals.openedition.org/terrain/`

Indexes utilises :

- `keyword`
- `theme`
- `place`

Terrain a servi de premiere revue de reference.

## Revue 2 : Cahiers des Amériques latines

- slug : `cal`
- nom : `Cahiers des Amériques latines`
- URL de base : `https://journals.openedition.org/cal/`

Indexes utilises :

- `keyword`
- `place`

Ici, il n'y a pas d'index `theme` configure dans le projet parce que la revue ne l'expose pas sous la meme forme que les autres revues traites.

## Revue 3 : Journal de la Société des américanistes

- slug : `jsa`
- nom : `Journal de la Société des américanistes`
- URL de base : `https://journals.openedition.org/jsa/`

Indexes utilises :

- `keyword`
- `theme`
- `place`

Cette revue est plus ancienne, plus lourde et plus plurilingue.

## Pourquoi passer par une configuration centralisee

Cette approche evite de dupliquer le code.

Le code de scraping reste le meme. Ce qui change d'une revue a l'autre, c'est surtout :

- l'URL de base
- les identifiants des pages d'index
- les fichiers de sortie

Donc, pour ajouter une nouvelle revue, il suffit en general de :

1. ajouter sa configuration
2. preparer son `journals_urls.json`
3. lancer le scraping
4. lancer la construction du dataset

## Ce que cela montre pour le projet

Le fait d'avoir pu passer de `terrain` a `cal` puis `jsa` sans changer toute l'architecture est un point important.

Cela montre que le projet n'est pas un scraper "jetable" pour une seule revue, mais une base reutilisable pour explorer plusieurs revues OpenEdition.
