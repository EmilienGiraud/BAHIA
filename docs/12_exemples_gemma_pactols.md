# Exemples Gemma + PACTOLS sur la revue Terrain

Ce document donne quelques exemples simples de résultats produits par Gemma 4 avec le thésaurus PACTOLS sur la revue `terrain`.

PACTOLS est utilisé ici comme vocabulaire contrôlé: Gemma ne choisit pas librement n'importe quel mot-clé. Pour chaque article, le pipeline cherche d'abord les termes PACTOLS les plus proches du texte, puis Gemma choisit ses mots-clés uniquement dans cette liste.

Le thésaurus importé contient deux grandes familles:

- `Pactols_Sujets`: notions, objets, pratiques, périodes, concepts documentaires.
- `Pactols_Lieux`: lieux géographiques ou noms propres géolocalisés.

Dans le test présenté ici, Gemma reçoit 60 candidats PACTOLS par article, puis produit 5 mots-clés généraux et 5 mots-clés spécialisés. Les exemples ci-dessous montrent des cas où le modèle retrouve une partie des mots-clés humains.

So

## Exemples

### 1. Parenté et famille

Article: ["Nouveaux pères" et "dernières épouses"](https://doi.org/10.4000/terrain.1714)

Mots-clés humains:

`alliance`, `droit`, `famille`, `filiation`, `occident`, `parenté`

Mots-clés Gemma/PactOLS:

`famille`, `droit`, `filiation`, `parenté`, `France`, `personne`, `mariage`, `époux`, `société`, `Europe`

Lecture rapide:
Gemma retrouve plusieurs notions centrales de l'indexation humaine: `famille`, `droit`, `filiation`, `parenté`. Les autres termes élargissent l'article vers le cadre social et géographique.

### 2. Tango, danse et violence

Article: [Tango, gifle et caresse](https://doi.org/10.4000/terrain.1113)

Mots-clés humains:

`Argentine`, `danse`, `rapports entre les sexes`, `tango`, `violence`

Mots-clés Gemma/PactOLS:

`violence`, `danse`, `culture`, `histoire`, `Argentine`, `dictature`

Lecture rapide:
Le modèle retrouve `Argentine`, `danse` et `violence`. Il ne retrouve pas directement `tango`, mais il situe correctement l'article dans un univers culturel, historique et politique.

### 3. Salsa, Cuba et danse

Article: [Sous le signe de la salsa](https://doi.org/10.4000/terrain.1055)

Mots-clés humains:

`Cuba`, `Toulouse`, `danse`, `féminin / masculin`, `métissages`, `salsa`

Mots-clés Gemma/PactOLS:

`danse`, `Toulouse`, `Africains`, `Amérique`, `musique`, `Cuba`, `Espagnols`, `public`

Lecture rapide:
Gemma retrouve les points d'ancrage forts: `danse`, `Toulouse`, `Cuba`. Il propose aussi des termes de contexte culturel comme `musique`, `Africains`, `Espagnols`.

### 4. Enfance et apprentissage

Article: [Être enfant à Rome](https://doi.org/10.4000/terrain.1534)

Mots-clés humains:

`Rome`, `apprentissage`, `enfant`, `vie civique`

Mots-clés Gemma/PactOLS:

`apprentissage`, `enfant`, `Rome`, `culture`, `homme`, `famille`, `vie`, `droit`, `société`, `rituel`

Lecture rapide:
Le modèle retrouve trois mots-clés humains sur quatre: `Rome`, `apprentissage`, `enfant`. Les termes ajoutés sont généraux mais cohérents avec le sujet.

### 5. Patrimoine et tradition

Article: [Des tuiles, des toits et des couleurs](https://doi.org/10.4000/terrain.1985)

Mots-clés humains:

`Bourgogne`, `industrie`, `patrimoine`, `région/terroir`, `tourisme`, `tradition`, `tuiles`

Mots-clés Gemma/PactOLS:

`tuile`, `tradition`, `patrimoine`, `Bourgogne`, `savoir-faire`, `histoire`, `production`, `château`, `gastronomie`, `territoire`

Lecture rapide:
Gemma retrouve bien `Bourgogne`, `patrimoine` et `tradition`. Il propose aussi `tuile`, qui est très proche du mot-clé humain `tuiles`.

## Bilan court

Ces exemples montrent que Gemma + PACTOLS peut produire des mots-clés documentaires cohérents quand les bons candidats sont présents dans la liste envoyée au modèle.

Les meilleurs cas sont ceux où les mots-clés humains correspondent à des notions ou lieux bien représentés dans PACTOLS: `famille`, `droit`, `danse`, `Cuba`, `Rome`, `patrimoine`, `Bourgogne`.

La limite principale reste la sélection des candidats: si la liste PACTOLS contient des termes trop génériques, trop spécialisés ou ambigus, Gemma peut les choisir même s'ils sont moins pertinents.
