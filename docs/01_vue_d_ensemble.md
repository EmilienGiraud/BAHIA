# Vue d'ensemble

## Objectif du depot

Ce projet sert a recuperer et structurer les mots-cles d'articles publies sur des revues OpenEdition.

Le but n'est pas seulement de telecharger des pages web. Le depot produit un ensemble de donnees propres et reexploitables pour :

- comparer les pratiques d'indexation entre revues
- compter et explorer les mots-cles
- preparer des analyses statistiques
- alimenter une base MongoDB
- proposer une interface simple d'exploration avec Streamlit

Dans le cadre du projet BAHIA, ce travail sert de base a une reflexion sur les pratiques d'indexation, la normalisation et, a terme, la construction d'un thesaurus.

## Idee generale

Le pipeline suit toujours la meme logique :

1. partir d'une liste d'URL de numeros pour une revue
2. scraper les numeros
3. scraper les articles contenus dans ces numeros
4. reconstruire les index de la revue sur le site OpenEdition
5. rattacher ces index aux articles
6. enregistrer le resultat brut en JSON
7. enregistrer le dataset final en JSON, en MongoDB, ou dans les deux

## Les deux niveaux de donnees

Le projet distingue deux niveaux.

### 1. Les donnees brutes

Ce sont les donnees extraites directement du site :

- les numeros
- les articles
- les auteurs

Elles sont utiles pour conserver une trace locale du scraping.

### 2. Le dataset structure

C'est la version propre et exploitable :

- chaque article contient le nom de la revue
- les articles sont relies a leur numero
- les auteurs sont integres proprement
- les vrais mots-cles OpenEdition sont rattaches a chaque article

C'est ce dataset qui sert pour les statistiques, MongoDB et Streamlit.

## Les briques principales du code

Le code metier est dans `openedition_scraper/`.

- `reviews.py`
  Configuration des revues supportees.
- `scrape.py`
  Scraping brut d'une revue.
- `extractors.py`
  Extraction des metadonnees depuis le HTML.
- `http_client.py`
  Gestion des requetes HTTP.
- `dataset_builder.py`
  Construction du dataset final.
- `db/mongo.py`
  Ecriture et lecture dans MongoDB.
- `streamlit_app.py`
  Interface d'exploration des mots-cles depuis MongoDB.

## Pourquoi cette architecture

Cette architecture a ete choisie pour separer les responsabilites :

- un morceau pour connaitre les revues
- un morceau pour scraper
- un morceau pour structurer
- un morceau pour stocker
- un morceau pour explorer

L'objectif est qu'on puisse ajouter une revue ou changer le mode de stockage sans recrire tout le projet.
