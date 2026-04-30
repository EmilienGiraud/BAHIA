# NLP et evaluation

## Pourquoi ajouter un pipeline NLP

Le projet sait deja :

- scraper les articles
- reconstruire les mots-cles OpenEdition
- produire un dataset structure

L'objectif du module NLP ajoute au projet n'est donc pas de "faire de l'intelligence artificielle" au sens large.

Il est plus simple et plus juste de dire que le projet ajoute :

- une chaine de pretraitement du texte
- une methode d'extraction automatique de mots-cles
- une comparaison avec les mots-cles de reference deja presents dans le dataset
- une mesure simple de la qualite obtenue

Autrement dit, le NLP sert ici a tester une hypothese :

- a partir du titre, du sous-titre et du resume d'un article,
- peut-on retrouver une partie des mots-cles documentaires renseignes sur OpenEdition ?

## Ce que le NLP prend en entree

Le module ne repart pas du HTML brut.

Il travaille directement a partir de `files/<slug>/dataset/articles.json`, c'est-a-dire la version deja structuree du projet.

Chaque article contient deja des champs utiles :

- `article_id`
- `title`
- `subtitle`
- `abstracts`
- `lang`
- `source_keywords`


Le NLP se concentre uniquement sur l'analyse textuelle.

## Le raisonnement suivi pour construire ce module

La logique retenue est volontairement simple et modulaire.

Au lieu de faire un seul gros script, le code a ete decoupe en plusieurs morceaux :

- `openedition_scraper/nlp/preprocess.py`
- `openedition_scraper/nlp/extractor.py`
- `openedition_scraper/nlp/evaluator.py`
- `openedition_scraper/nlp/pipeline.py`
- `openedition_scraper/nlp/main.py`

Cette separation suit le raisonnement suivant :

1. construire un texte d'entree propre
2. normaliser ce texte
3. appliquer une methode d'extraction
4. comparer avec les mots-cles de reference
5. produire un resultat reutilisable

L'idee est qu'on puisse changer une methode d'extraction sans devoir recrire tout le reste.

## Etape 1 : construire le texte d'entree

La premiere question a regler etait :

- quel texte faut-il donner au pipeline ?

Le choix retenu pour cette premiere version est :

- `title`
- `subtitle`
- un resume choisi depuis `abstracts`

Cette logique est implementee dans `preprocess.py`.

Le systeme cherche d'abord :

- un champ `abstract` simple s'il existe

Sinon, il regarde `abstracts` et choisit :

- d'abord la langue principale de l'article
- puis un ordre de secours (`fr`, `en`, `es`, `pt`)
- puis le premier resume non vide trouve

Ensuite, ces morceaux sont concatenees en un seul texte.

Le raisonnement est simple :

- le titre donne le sujet
- le sous-titre apporte du contexte
- le resume concentre l'information semantique principale

Pour une V1, cela fournit un bon compromis entre richesse et simplicite.

## Etape 2 : normaliser le texte

Avant extraction, le texte est normalise.

Le module :

- passe en minuscules
- enleve les accents
- harmonise les apostrophes
- compacte les espaces

Cette normalisation est utile pour deux raisons.

### Pour l'entree

Elle reduit les variations superficielles :

- majuscules
- accents
- espaces multiples

### Pour la comparaison

Elle permet de comparer :

- les mots-cles proposes par le pipeline
- les mots-cles de reference du dataset

sur une base plus stable.

Par exemple, cela evite qu'un simple ecart de casse ou d'accent fasse rater une correspondance evidente.

## Etape 3 : proposer plusieurs methodes d'extraction

Le module a ete concu pour accepter plusieurs methodes.

Trois modes existent dans cette version :

- `simple`
- `tfidf`
- `keybert`

### Methode `simple`

Cette methode ne depend d'aucune bibliotheque externe.

Elle :

- tokenise le texte
- supprime une partie des mots-outils
- genere des candidats en unigrammes et bigrammes
- score ces candidats par frequence et taille

Cette methode sert surtout de baseline locale :

- elle est facile a lancer
- elle permet de tester tout le pipeline meme sans dependances NLP supplementaires

### Methode `tfidf`

Cette methode utilise `scikit-learn`.

Le principe de TF-IDF est de valoriser les termes qui sont :

- presents dans un document
- mais pas trop communs dans l'ensemble du corpus

Dans le projet, cela donne :

- vectorisation des textes du lot d'articles
- recuperation des termes les mieux scores pour chaque article

TF-IDF est une methode classique, rapide et interpretable.

En revanche, elle reste essentiellement lexicale :

- elle detecte des termes saillants
- mais pas forcement des mots-cles documentaires au sens editorial

### Methode `KeyBERT`

Cette methode utilise `keybert`.

L'idee de KeyBERT est differente :

- representer le texte de maniere plus semantique
- chercher les mots ou groupes de mots les plus proches du contenu global

Sur le papier, on peut esperer :

- moins de bruit lexical brut
- une meilleure pertinence semantique

Mais dans la pratique, la qualite depend beaucoup :

- de la langue
- de la qualite des embeddings
- de la longueur du texte
- du decalage entre langage du resume et langage documentaire

Dans la V2, KeyBERT utilise explicitement un modele multilingue par defaut :

- `paraphrase-multilingual-MiniLM-L12-v2`

Ce choix est plus adapte au projet qu'un modele principalement anglais, car les corpus peuvent contenir du francais, de l'anglais, de l'espagnol ou du portugais.

Le modele peut aussi etre change depuis la ligne de commande avec :

```bash
--keybert-model nom-du-modele
```

Par exemple :

```bash
python3 -m openedition_scraper.nlp.main --review terrain --method keybert --keybert-model distiluse-base-multilingual-cased-v2
```

Pour eviter que KeyBERT soit trop lent sur le texte integral, deux optimisations ont ete ajoutees :

- le modele KeyBERT est garde en cache pendant le run
- les articles sont envoyes a KeyBERT par lots avec `--keybert-batch-size`

Le texte integral peut aussi etre limite aux premiers paragraphes avec :

```bash
--max-fulltext-paragraphs 8
```

Cette limite est importante pour les tests rapides, car certains articles ont plusieurs dizaines de milliers de caracteres.

Pour prendre vraiment tout le texte integral, il faut passer :

```bash
--max-fulltext-paragraphs 0
```

Dans ce cas, le traitement sera plus long.

## Etape 4 : comparer avec les mots-cles de reference

Une fois les mots-cles proposes, le module les compare a `source_keywords`.

La comparaison est faite article par article.

Le module calcule :

- `matched`
- `missing`
- `extra`
- `precision`
- `recall`
- `f1`

Le sens de ces mesures est le suivant.

### Precision

Parmi les mots-cles proposes automatiquement :

- quelle proportion etait correcte ?

Une precision faible veut dire :

- le systeme propose beaucoup de bruit

### Recall

Parmi les mots-cles de reference :

- quelle proportion a ete retrouvee ?

Un recall faible veut dire :

- le systeme passe a cote d'une grande partie de l'annotation humaine

### F1

Le score `F1` combine precision et recall.

Il est utile quand on veut un indicateur synthetique.

## Etape 5 : exporter les resultats

Le pipeline ne se contente pas d'afficher des mots-cles dans le terminal.

Il produit un JSON complet contenant :

- des metadonnees de run
- un resume global
- le detail article par article

Cela permet :

- de garder une trace d'une experience
- de comparer plusieurs methodes
- de faire ensuite de la visualisation ou du stockage en base

## Les resultats obtenus pour `terrain`

Les mesures suivantes ont ete obtenues sur la revue `terrain`.

Le corpus contient :

- `891` articles au total
- `478` articles avec au moins un mot-cle de reference

Cela veut dire qu'une partie importante du corpus n'est pas evaluable du point de vue des mots-cles :

- `413` articles n'ont pas de `source_keywords`

L'evaluation reelle porte donc surtout sur le sous-ensemble annote.

## Resultats TF-IDF

Resume :

- `article_count`: `891`
- `articles_with_reference_keywords`: `478`
- `articles_with_matches`: `291`
- `total_reference_keywords`: `2385`
- `total_predicted_keywords`: `6612`
- `total_matched_keywords`: `430`
- `mean_precision`: `0.0603`
- `mean_recall`: `0.0987`
- `mean_f1`: `0.0741`

### Comment lire ces chiffres

#### 1. Nombre d'articles traites

`891` articles ont ete passes dans le pipeline.

De ce point de vue, le run couvre bien tout le dataset `terrain`.

#### 2. Nombre d'articles avec reference

`478` articles seulement ont des mots-cles de reference.

Autrement dit :

- environ `53,6 %` du corpus est evaluable

#### 3. Nombre d'articles avec au moins un match

`291` articles ont obtenu au moins une correspondance entre prediction et reference.

Cela represente :

- environ `32,7 %` de tous les articles
- environ `60,9 %` des articles annotes

Ce point est important.

Il montre que TF-IDF retrouve souvent quelque chose, meme si ce quelque chose reste partiel.

#### 4. Nombre total de mots-cles de reference

`2385` mots-cles de reference sont presents sur l'ensemble du corpus evalue.

Cela donne en moyenne :

- environ `5` mots-cles de reference par article annote

La cible n'est donc pas triviale.

#### 5. Nombre total de mots-cles proposes

`6612` mots-cles ont ete proposes par TF-IDF.

Cela fait :

- environ `7,4` mots-cles proposes par article

Le systeme est donc assez bavard.

#### 6. Nombre total de mots-cles correctement retrouves

`430` mots-cles de reference ont ete retrouves.

Cela donne :

- environ `0,48` mot-cle correct par article sur l'ensemble du corpus
- environ `0,90` mot-cle correct par article annote

TF-IDF arrive donc a retrouver une partie du signal, mais assez modestement.

### Interpretation generale de TF-IDF

Les scores moyens sont faibles :

- precision autour de `6 %`
- recall autour de `9,9 %`
- F1 autour de `7,4 %`

Cela veut dire :

- beaucoup de termes proposes ne correspondent pas aux mots-cles de reference
- une grande partie des mots-cles humains n'est pas retrouvee

Malgre cela, TF-IDF constitue une baseline interessante :

- il marche sur tout le corpus
- il reste simple a expliquer
- il retrouve plus de mots-cles que KeyBERT dans les tests actuels

## Resultats KeyBERT

Resume :

- `article_count`: `891`
- `articles_with_reference_keywords`: `478`
- `articles_with_matches`: `132`
- `total_reference_keywords`: `2385`
- `total_predicted_keywords`: `6646`
- `total_matched_keywords`: `143`
- `mean_precision`: `0.0201`
- `mean_recall`: `0.0337`
- `mean_f1`: `0.0249`

### Comment lire ces chiffres

#### 1. Nombre d'articles traites

Comme pour TF-IDF, le pipeline a bien traite les `891` articles du dataset.

#### 2. Nombre d'articles avec au moins un match

`132` articles seulement ont obtenu au moins un match.

Cela represente :

- environ `14,8 %` de tous les articles
- environ `27,6 %` des articles annotes

Ce chiffre est nettement plus faible que pour TF-IDF.

#### 3. Nombre total de mots-cles proposes

`6646` mots-cles ont ete proposes par KeyBERT.

On est donc sur un volume de sortie tres proche de TF-IDF.

Le systeme ne propose pas moins de termes, mais ces termes matchent moins souvent avec la reference.

#### 4. Nombre total de mots-cles correctement retrouves

`143` mots-cles ont ete retrouves.

C'est beaucoup moins que les `430` retrouves par TF-IDF.

### Interpretation generale de KeyBERT

Les scores moyens sont plus faibles que TF-IDF :

- precision autour de `2 %`
- recall autour de `3,4 %`
- F1 autour de `2,5 %`

Dans cette configuration, KeyBERT performe donc moins bien.

Ce resultat peut surprendre, parce que KeyBERT est souvent presente comme une methode plus "intelligente".

Mais ici, plusieurs facteurs peuvent l'expliquer :

- les resumes sont parfois courts ou heterogenes
- le corpus est multilingue
- les mots-cles OpenEdition relevent d'une logique documentaire particuliere
- les meilleurs termes semantiques d'un resume ne sont pas forcement les mots-cles documentaires choisis par la revue

## Comparaison TF-IDF / KeyBERT

Dans l'etat actuel des tests, TF-IDF est meilleur que KeyBERT sur tous les indicateurs principaux.

### Sur les articles avec au moins un match

- TF-IDF : `291`
- KeyBERT : `132`

TF-IDF retrouve plus souvent au moins une bonne reponse.

### Sur le nombre total de mots-cles correctement retrouves

- TF-IDF : `430`
- KeyBERT : `143`

TF-IDF retrouve environ trois fois plus de mots-cles corrects.

### Sur la precision moyenne

- TF-IDF : `0.0603`
- KeyBERT : `0.0201`

TF-IDF fait moins de bruit relatif.

### Sur le recall moyen

- TF-IDF : `0.0987`
- KeyBERT : `0.0337`

TF-IDF retrouve une plus grande partie des mots-cles humains.

### Sur le F1 moyen

- TF-IDF : `0.0741`
- KeyBERT : `0.0249`

TF-IDF reste devant sur la mesure synthetique.

## Ce que disent vraiment ces experiences

Ces tests montrent plusieurs choses.

### 1. Le pipeline fonctionne techniquement

Le projet sait maintenant :

- charger les articles structures
- construire un texte d'entree
- appliquer plusieurs methodes
- comparer automatiquement les sorties
- enregistrer les resultats

De ce point de vue, le module NLP est bien integre au projet.

### 2. La tache est difficile

Retrouver les mots-cles OpenEdition n'est pas equivalent a extraire les mots les plus saillants d'un resume.

Les mots-cles de reference sont souvent :

- plus documentaires
- plus normalises
- parfois plus abstraits que le vocabulaire effectivement present dans le texte

### 3. Une methode "plus avancee" n'est pas forcement meilleure

Dans ce corpus et avec cette evaluation :

- KeyBERT ne depasse pas TF-IDF

Cela rappelle qu'il faut toujours mesurer les performances dans le contexte reel du projet.

## Limites de cette premiere version

Le module ajoute est une V1.

Il permet de travailler proprement, mais il reste plusieurs limites.

- pas de lemmatisation
- pas de thesaurus ou de dictionnaire de synonymes
- pas de normalisation documentaire avancee
- pas de strategie multilingue fine
- pas encore d'ecriture Mongo pour les resultats NLP
- pas encore d'interface dediee dans Streamlit

Il faut donc voir ces premiers resultats comme :

- une base de travail
- une baseline methodologique
- un point de depart pour des comparaisons plus ambitieuses

## Suite logique

Les prochaines etapes les plus utiles seraient :

1. comparer systematiquement `simple`, `tfidf` et `keybert`
2. analyser des exemples article par article
3. ajouter une comparaison plus souple avec synonymes ou fuzzy matching
4. tester une vraie strategie multilingue
5. stocker les runs NLP pour suivre les experiences dans le temps

## En resume

Le NLP ajoute au projet ne remplace pas le scraping ni le dataset.

Il se branche par-dessus eux pour essayer de reconstituer automatiquement les mots-cles d'un article.

Le pipeline mis en place :

- prepare le texte
- applique une methode d'extraction
- compare avec les mots-cles de reference
- mesure la qualite obtenue

Dans l'etat actuel des tests sur `terrain` :

- TF-IDF fournit la meilleure baseline
- KeyBERT reste plus faible dans cette configuration

Le principal resultat n'est donc pas seulement un score.

Le principal resultat est d'avoir maintenant une chaine de travail propre pour experimenter, comparer et ameliorer les methodes d'extraction de mots-cles dans le projet.

## Evolution apportee dans la V2

Les premiers resultats ont montre une limite importante :

- le probleme n'est pas seulement d'extraire des termes importants
- il faut aussi rapprocher le langage du texte du langage documentaire

Le module NLP a donc ete etendu pour repondre plus directement a ce diagnostic.

## 1. Le texte d'entree est maintenant configurable

La V1 utilisait surtout :

- `title + subtitle + abstract`

La V2 permet de tester plusieurs configurations sans changer le code :

- `title_only`
- `abstract_only`
- `title_abstract`
- `title_subtitle_abstract`
- `fulltext_only`
- `title_subtitle_abstract_fulltext`

Cette evolution permet de verifier une hypothese importante :

- parfois, ajouter plus de texte aide
- parfois, cela ajoute surtout du bruit

Le pipeline peut donc maintenant comparer plusieurs formes de texte d'entree au lieu de supposer qu'une seule combinaison est optimale.

## 2. La normalisation des mots-cles est plus forte

La V1 faisait surtout :

- minuscules
- suppression des accents
- nettoyage simple

La V2 ajoute une normalisation plus documentaire :

- reduction de certaines formes au singulier
- suppression de petits mots-outils dans les mots-cles
- harmonisation de variantes frequentes
- normalisation de certaines formes de siecles

Exemples de logique ajoutee :

- `amérindiens` et `indiens d'amerique` peuvent se rapprocher
- `xixe siecle` peut etre ramene vers une forme plus uniforme
- certaines variations singulier/pluriel deviennent comparables

L'objectif n'est pas de faire une lemmatisation parfaite, mais de reduire une partie des faux ecarts de surface.

## 3. L'evaluation existe maintenant en deux niveaux

La V1 reposait surtout sur une logique stricte :

- un mot-cle predit devait correspondre exactement au mot-cle de reference normalise

La V2 distingue maintenant :

- une evaluation `strict`
- une evaluation `relaxed`

### Evaluation stricte

Elle garde la logique de baseline :

- comparer des formes normalisees mais proches de l'expression originale

Elle reste utile pour mesurer :

- la capacite a retrouver exactement le vocabulaire documentaire attendu

### Evaluation souple

Elle ajoute :

- une normalisation plus agressive
- la reduction de variantes
- un rapprochement flou optionnel avec `rapidfuzz`

Cette seconde lecture permet de distinguer :

- les vrais echecs
- les cas ou le pipeline trouve quelque chose de proche, mais pas identique a la reference

Autrement dit, la V2 ne remplace pas l'evaluation stricte.
Elle ajoute une evaluation complementaire plus proche du raisonnement documentaire reel.

## 4. Les resultats sont maintenant resumes par langue

La V1 donnait surtout un score global.

La V2 ajoute un resume `by_language`.

Cela permet de repondre a des questions qui etaient jusqu'ici melangees :

- la methode marche-t-elle mieux en francais qu'en anglais ?
- certains faibles scores viennent-ils surtout du multilinguisme ?
- faut-il adapter la normalisation selon la langue ?

Cette evolution est importante, parce qu'un score global unique peut cacher des comportements tres differents selon les langues du corpus.

## 5. TF-IDF est mieux controle

La methode TF-IDF etait deja la meilleure baseline.

La V2 ajoute plusieurs leviers de reglage :

- `top_n`
- `ngram_range`
- `min_df`
- `max_df`

Le pipeline peut donc maintenant tester plus proprement :

- moins de mots-cles proposes
- plus ou moins de bigrammes
- des termes trop rares ou trop frequents a filtrer

L'objectif est d'ameliorer l'equilibre entre :

- precision
- recall
- bruit lexical

## 6. L'extraction est desormais groupee par langue

Pour `tfidf` et `keybert`, la V2 traite les articles par groupes de langue avant extraction.

Cela permet de mieux aligner :

- les stopwords
- les statistiques lexicales
- la comparaison des documents entre eux

Cette evolution est particulierement utile pour eviter qu'un corpus tres majoritairement francais perturbe inutilement les articles d'une autre langue dans la vectorisation.

## 7. Ce que change cette evolution dans le projet

Le pipeline n'est plus seulement une baseline de demonstration.

Il devient une base d'experimentation plus rigoureuse.

La V2 permet maintenant de tester de maniere explicite :

1. plusieurs formes de texte d'entree
2. plusieurs reglages d'extraction
3. deux niveaux d'evaluation
4. des resultats par langue

Cela rapproche le projet d'une logique plus juste :

- on ne cherche pas seulement a extraire des mots saillants
- on cherche a rapprocher un texte libre d'un vocabulaire documentaire

## 8. Exemples de commandes utiles

Quelques commandes deviennent particulierement utiles pour les experiences conseillees.

Comparer plusieurs tailles de sortie :

```bash
python3 -m openedition_scraper.nlp.main --review terrain --method tfidf --top-n 3
python3 -m openedition_scraper.nlp.main --review terrain --method tfidf --top-n 5
python3 -m openedition_scraper.nlp.main --review terrain --method tfidf --top-n 8
```

Comparer plusieurs textes d'entree :

```bash
python3 -m openedition_scraper.nlp.main --review terrain --method simple --input-mode title_abstract
python3 -m openedition_scraper.nlp.main --review terrain --method simple --input-mode abstract_only
python3 -m openedition_scraper.nlp.main --review terrain --method simple --input-mode title_subtitle_abstract_fulltext
```

Tester une evaluation plus souple :

```bash
python3 -m openedition_scraper.nlp.main --review terrain --method simple --fuzzy-threshold 85
```

Mieux controler TF-IDF :

```bash
python3 -m openedition_scraper.nlp.main --review terrain --method tfidf --top-n 5 --min-df 2 --max-df 0.8
```

## 9. Sens de cette evolution

Le point central reste le meme :

- le probleme a traiter ressemble plus a de l'indexation documentaire assistee qu'a une simple extraction de mots-cles libre

Les ameliorations ajoutees dans cette V2 vont dans ce sens :

- elles ne supposent plus qu'un match exact suffit a juger la qualite
- elles donnent plus de prises pour analyser les erreurs
- elles rendent les experiences plus comparables et plus utiles

Le prochain niveau logique sera ensuite :

- d'analyser les erreurs article par article
- de construire des variantes controlees a partir des cas reels
- puis, a terme, de rapprocher le texte d'un vocabulaire documentaire plus structure
