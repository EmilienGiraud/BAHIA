# Statistiques

Ce dossier contient un notebook d'exploration des mots-cles des revues scrapees.
Il charge automatiquement toutes les revues qui ont un fichier `files/<slug>/dataset/articles.json`.

Notebook principal :

- `analyse_keywords.ipynb`

Le notebook couvre :

- le volume d'articles par revue
- la couverture des `source_keywords`
- l'evolution des articles et des mots-cles par annee
- les top mots-cles par revue
- les mots-cles partages et specifiques
- les trajectoires temporelles des mots-cles dominants

Installation minimale :

```bash
pip install -r statistiques/requirements.txt
```

Ouverture :

```bash
jupyter lab statistiques/analyse_keywords.ipynb
```
