# PACTOLS

Ce dossier contient l'export français du thésaurus PACTOLS utilisé comme
vocabulaire contrôlé externe pour les expériences LLM.

Source: CNRS-Frantiq  
Site: <https://pactols.frantiq.fr/index.xhtml>  
Licence: ODbL  
Crédit à conserver: CNRS-Frantiq

PACTOLS est principalement destiné à l'indexation des ressources en archéologie,
de la Préhistoire à la période contemporaine, et en sciences de l'Antiquité.
Il peut couvrir certains sujets anthropologiques, notamment les groupes humains,
les cultures matérielles, les pratiques funéraires et les lieux, mais il ne
constitue pas un thésaurus général de toute l'anthropologie.

Le fichier `pactols_concepts_fr.json` regroupe:

- `Pactols_Sujets` (`TH_1`);
- `Pactols_Lieux` (`th17`);
- les libellés préférentiels français;
- les identifiants de concepts et les identifiants ARK.

## Synchronisation

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run openedition-pactols-import
```

## Import MongoDB

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run openedition-pactols-import \
  --input files/thesaurus/pactols/pactols_concepts_fr.json \
  --mongo
```

L'import utilise `MONGODB_URI` et `MONGODB_DB_NAME`. Sur Clever Cloud, il accepte
aussi `MONGODB_ADDON_URI` et `MONGODB_ADDON_DB`.

## Étude CAL avec PACTOLS strict

Le script CAL fournit à Gemma une liste de candidats PACTOLS par article et
supprime toute sortie qui ne peut pas être alignée à un concept du thésaurus.

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run openedition-cal-study \
  --limit 20 \
  --force
```
