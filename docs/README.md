# Documentation du projet

Cette documentation complete le `README.md` principal.

Elle est faite pour expliquer le projet sans entrer trop loin dans les details techniques, tout en restant assez precise pour qu'une autre personne puisse comprendre :

- ce que scrape le depot
- comment le pipeline est organise
- comment les revues sont ajoutees
- comment MongoDB est utilise
- pourquoi `uv` a ete mis en place
- ou se trouvent les donnees et les sorties

## Sommaire

- [Vue d'ensemble](./01_vue_d_ensemble.md)
- [Fonctionnement du scraping](./02_scraping.md)
- [Revues supportees](./03_revues.md)
- [MongoDB](./04_mongodb.md)
- [Gestion Python avec uv](./05_uv.md)
- [Organisation des fichiers](./06_fichiers_et_donnees.md)
- [NLP et evaluation](./07_nlp.md)
- [LLM local](./08_llm_local.md)

## Lecture conseillee

Si tu decouvres le projet :

1. lire [Vue d'ensemble](./01_vue_d_ensemble.md)
2. lire [Fonctionnement du scraping](./02_scraping.md)
3. lire [Revues supportees](./03_revues.md)
4. lire [MongoDB](./04_mongodb.md) si tu veux comprendre la base
5. lire [Gestion Python avec uv](./05_uv.md) si tu veux relancer le projet
6. lire [NLP et evaluation](./07_nlp.md) si tu veux comprendre l'extraction automatique de mots-cles
7. lire [LLM local](./08_llm_local.md) si tu veux tester un modele local comme methode d'indexation
