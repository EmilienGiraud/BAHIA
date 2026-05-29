# LLM local pour l'extraction de mots-cles

## Pourquoi ajouter un dossier `llm`

Le projet possede deja plusieurs methodes d'extraction :

- `simple`
- `tfidf`
- `keybert`

Le dossier `openedition_scraper/llm` ajoute une approche differente :

- utiliser un modele de langage avec Ollama ou une API compatible OpenAI/LiteLLM
- lui demander des mots-cles documentaires
- nettoyer sa reponse
- comparer les mots-cles proposes aux `source_keywords`
- produire les memes metriques que le pipeline NLP

L'objectif n'est pas de remplacer TF-IDF.

L'objectif est de tester si un LLM local peut mieux rapprocher :

- le texte libre d'un article
- le vocabulaire documentaire attendu

## Choix technique actuel

Le module peut maintenant utiliser deux fournisseurs :

- `ollama` pour lancer un modele local
- `litellm` pour appeler l'API distante de l'IUT

Pour les tests locaux legers, le modele conseille est :

```text
gemma3:1b
```

Ce modele est interessant pour demarrer :

- il est petit
- il tourne localement
- il repond assez vite
- il permet de tester le pipeline sans API distante

Mais il faut garder en tete une limite importante :

- comme il est petit, il respecte parfois mal le JSON
- il peut partir en resume si le prompt est trop long
- il peut proposer trop de mots-cles

C'est pour cela que le pipeline contient maintenant un post-traitement plus strict.

## Installation d'Ollama

Installation Linux :

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Verifier l'installation :

```bash
ollama -v
```

Lancer le serveur :

```bash
ollama serve
```

Si le message suivant apparait :

```text
bind: address already in use
```

cela veut dire qu'Ollama tourne deja.

Telecharger le petit modele :

```bash
ollama pull gemma3:1b
```

Tester le modele :

```bash
ollama run gemma3:1b
```

## Organisation du code

Le module est organise ainsi :

```text
openedition_scraper/llm/
├── client.py
├── prompts.py
├── pipeline.py
└── main.py
```

### `client.py`

Contient les clients LLM.

Il y a maintenant :

- `OllamaClient` pour Ollama local
- `LiteLLMClient` pour l'API distante compatible OpenAI

Le client Ollama appelle :

```text
http://localhost:11434/api/generate
```

Le client LiteLLM appelle :

```text
https://litellm.k8s.iut-larochelle.fr/v1/chat/completions
```

La cle API n'est pas stockee dans le code.

Elle doit etre fournie par une variable d'environnement :

```bash
export LITELLM_API_KEY="votre-cle"
```

Le client peut demander une reponse JSON avec :

```python
"format": "json"
```

Mais certains petits modeles peuvent quand meme produire une reponse imparfaite.

Le pipeline conserve donc aussi la reponse brute en cas d'erreur.

### `prompts.py`

Contient le prompt envoye au modele.

La version actuelle est :

```text
documentary_keywords_v4_controlled
```

Cette version demande des mots-cles documentaires plus proches du style d'indexation.

Le but est de pousser le modele vers :

- des categories documentaires stables
- des mots-cles courts
- des termes plus proches de `source_keywords`

### `pipeline.py`

Orchestre le traitement :

1. construire le texte d'entree
2. construire le prompt
3. appeler Ollama
4. parser la reponse JSON
5. nettoyer les mots-cles
6. aligner les sorties sur un vocabulaire controle derive de `source_keywords`
7. reranker les candidats
8. comparer avec les mots-cles de reference
9. produire un JSON de resultats

### `main.py`

Expose la commande :

```bash
uv run python -m openedition_scraper.llm.main
```

## Le prompt actuel

Le prompt demande au modele :

- de choisir des mots-cles documentaires
- de repondre uniquement en JSON
- de ne pas resumer
- d'expliquer ses choix uniquement dans un bloc JSON dedie
- d'eviter les mots trop vagues
- de privilegier les notions d'indexation, populations, lieux, periodes et objets sociaux ou culturels
- de preferer une categorie documentaire a une simple paraphrase du texte

Le format attendu est :

```json
{
  "general_keywords": ["mot-cle general 1", "mot-cle general 2", "mot-cle general 3", "mot-cle general 4", "mot-cle general 5"],
  "specialized_keywords": ["mot-cle specialise 1", "mot-cle specialise 2", "mot-cle specialise 3", "mot-cle specialise 4", "mot-cle specialise 5"],
  "selection_explanation": {
    "general_keywords": "Pourquoi ces categories generales indexent l'article.",
    "specialized_keywords": "Pourquoi ces termes specialises sont centraux dans l'article.",
    "selection_method": "Comment les mots-cles ont ete choisis."
  }
}
```

Le bloc `selection_explanation` sert a comprendre comment le modele choisit ses mots-cles.  
Il ne doit pas devenir un resume de l'article.

Le vocabulaire controle complet n'est pas injecte dans le contexte, pour eviter :

- une latence inutile
- un contexte trop lourd
- un couplage trop fort entre prompt et corpus

## Post-traitement des mots-cles

Le LLM ne controle pas toujours parfaitement sa sortie.

Le pipeline V4 applique maintenant plusieurs couches :

- suppression des doublons
- suppression des puces et numeros
- normalisation avec la meme logique que le NLP
- suppression de termes trop generiques
- alignement vers un vocabulaire controle du corpus
- reranking final
- limitation stricte a `top_n`

Les mots suivants sont filtres automatiquement :

```text
analyse, article, chapitre, chimie, conclusion, contexte, document,
etude, exemple, introduction, probleme, question, recherche, science,
texte, theme
```

La V4 ajoute aussi un vocabulaire controle construit a partir de `source_keywords`.

Si le LLM propose une forme libre proche d'un mot-cle documentaire connu, le pipeline peut la remapper vers cette forme documentaire.

Exemple :

- `espaces domestiques` peut devenir `espace domestique`
- `relations intergenerationnelles` peut devenir `relations intergénérationnelles`

Exemple :

```python
["chimie", "pensee", "animal", "animal", "science", "langage"]
```

devient :

```python
["pensee", "animal", "langage"]
```

## Sortie JSON compacte

Par defaut, la sortie LLM est maintenant compacte.

Chaque article contient surtout :

```json
{
  "article_id": 934,
  "review_slug": "terrain",
  "lang": "fr",
  "title": "...",
  "subtitle": "...",
  "input_text": "...",
  "llm_response": {
    "keywords": ["animal", "pensee", "langage"]
  },
  "reference_keywords": ["animal", "conscience", "langage"],
  "comparison": {
    "matched": ["animal", "langage"],
    "matched_count": 2
  }
}
```

Le fichier garde aussi un bloc global :

- `summary.strict`
- `summary.relaxed`
- `summary.by_language`

Si le modele ne renvoie pas un JSON correct, le pipeline ajoute :

```json
"parse_error": "..."
```

et continue le traitement.

## Sortie complete

Pour retrouver l'ancienne sortie detaillee, il faut ajouter :

```bash
--full-output
```

Cela ajoute notamment :

- le prompt complet
- la reponse brute du LLM
- les mots-cles parses
- `comparison_strict`
- `comparison_relaxed`

## Dossier des resultats

Les resultats sont ranges dans :

```text
files/<revue>/resultats/
```

Pour `terrain`, les sorties LLM vont dans :

```text
files/terrain/resultats/selected/llm/
files/terrain/resultats/archive/llm/
```

Les autres methodes sont rangees dans :

```text
files/terrain/resultats/selected/nlp/
files/terrain/resultats/archive/nlp/
```

## Tester le prompt sans appeler le modele

Le mode `--dry-run` genere le prompt sans appeler Ollama.

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python -m openedition_scraper.llm.main \
  --review terrain \
  --limit 1 \
  --dry-run \
  --output files/terrain/resultats/archive/llm/manual_tests/terrain_llm_prompt_test.json
```

## Test rapide avec Gemma

Pour tester `gemma3:1b` sur 10 articles avec titre, resume et premiers paragraphes :

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python -m openedition_scraper.llm.main \
  --review terrain \
  --model gemma3:1b \
  --input-mode title_subtitle_abstract_fulltext \
  --max-fulltext-paragraphs 8 \
  --max-input-chars 8000 \
  --top-n 5 \
  --limit 10 \
  --temperature 0 \
  --num-predict 256 \
  --controlled-vocabulary \
  --controlled-vocab-fuzzy-threshold 90 \
  --fuzzy-threshold 85 \
  --output files/terrain/resultats/archive/llm/gemma3_local/terrain_llm_gemma3_1b_v4_controlled_10.json
```

Cette commande est conseillee pour commencer.

Elle evite d'envoyer trop de texte au petit modele.

## Test avec l'API LiteLLM de l'IUT

Pour appeler le modele distant `google/gemma-4-E4B-it`, il faut d'abord definir la cle API dans le terminal :

```bash
export LITELLM_API_KEY="votre-cle"
```

Puis lancer :

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python -m openedition_scraper.llm.main \
  --review terrain \
  --provider litellm \
  --api-base-url https://litellm.k8s.iut-larochelle.fr/v1 \
  --model google/gemma-4-E4B-it \
  --input-mode title_subtitle_abstract_fulltext \
  --max-fulltext-paragraphs 3 \
  --max-input-chars 4000 \
  --top-n 5 \
  --limit 10 \
  --temperature 0 \
  --num-predict 256 \
  --controlled-vocabulary \
  --controlled-vocab-fuzzy-threshold 90 \
  --fuzzy-threshold 85 \
  --output files/terrain/resultats/archive/llm/gemma4_legacy/terrain_litellm_gemma4_test.json
```

Cette commande fait la meme tache que Gemma via Ollama, mais en passant par l'API distante.

Elle est utile pour comparer :

- le petit modele local `gemma3:1b`
- le modele distant `google/gemma-4-E4B-it`
- TF-IDF et KeyBERT

## Test sur texte integral

Pour utiliser tout le texte integral, il faut passer :

```bash
--max-fulltext-paragraphs 0
```

Exemple limite a 4 articles :

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python -m openedition_scraper.llm.main \
  --review terrain \
  --model gemma3:1b \
  --input-mode fulltext_only \
  --max-fulltext-paragraphs 0 \
  --max-input-chars 12000 \
  --top-n 5 \
  --limit 4 \
  --temperature 0 \
  --num-predict 128 \
  --fuzzy-threshold 85 \
  --output files/terrain/resultats/archive/llm/gemma3_local/terrain_llm_gemma3_1b_fulltext_4.json
```

Ce mode est plus lent.

Il faut le tester sur un petit `--limit` avant de lancer plus largement.

## Parametres importants

`--model`

- modele utilise par le fournisseur choisi
- exemple Ollama : `gemma3:1b`
- exemple LiteLLM : `google/gemma-4-E4B-it`

`--provider`

- choisit le fournisseur LLM
- `ollama` lance le modele local
- `litellm` appelle l'API distante

`--ollama-url`

- adresse du serveur Ollama
- par defaut : `http://localhost:11434`

`--api-base-url`

- adresse de l'API LiteLLM
- utilise seulement avec `--provider litellm`
- valeur IUT : `https://litellm.k8s.iut-larochelle.fr/v1`

`--api-key-env`

- nom de la variable d'environnement qui contient la cle API
- par defaut : `LITELLM_API_KEY`
- permet d'eviter d'ecrire la cle dans le code ou dans les fichiers de resultats

`--input-mode`

- choisit le texte donne au LLM
- exemples : `title_subtitle_abstract`, `fulltext_only`, `title_subtitle_abstract_fulltext`

`--max-fulltext-paragraphs`

- limite le nombre de paragraphes de texte integral
- `8` est conseille pour les tests
- `0` signifie tout prendre

`--max-input-chars`

- limite le nombre de caracteres envoyes au LLM
- utile pour eviter que Gemma parte en resume ou prenne trop de temps

`--top-n`

- nombre de mots-cles demandes et conserves apres nettoyage

`--temperature`

- controle la variabilite
- `0` est recommande pour comparer les scores

`--num-predict`

- limite la longueur de la reponse
- `128` suffit pour un petit JSON de mots-cles

`--fuzzy-threshold`

- ne change pas la generation
- sert seulement a l'evaluation souple

`--controlled-vocabulary`

- active l'alignement des mots-cles LLM vers un vocabulaire controle du corpus
- actif par defaut
- peut etre desactive avec `--no-controlled-vocabulary`

`--controlled-vocab-fuzzy-threshold`

- seuil de similarite pour mapper un mot-cle LLM vers le vocabulaire controle
- plus il est haut, plus l'alignement est strict
- valeur V4 recommande : `90`

`--rerank-with-tfidf`

- ajoute un signal lexical TF-IDF pour reranker les candidats du LLM
- ne remplace pas le LLM
- sert a renforcer les termes effectivement presents dans le texte

`--tfidf-candidate-count`

- nombre de candidats TF-IDF utilises pour le reranking hybride
- valeur pratique : `6` a `10`

`--dry-run`

- genere les prompts sans appeler Ollama

`--full-output`

- active la sortie detaillee complete

## Lire les resultats

Le plus important est :

- `summary.strict.mean_f1`
- `summary.relaxed.mean_f1`
- `results[*].llm_response.keywords`
- `results[*].reference_keywords`
- `results[*].comparison.matched`

Il faut aussi regarder qualitativement si le LLM :

- propose des mots vraiment documentaires
- reste trop general
- invente des termes
- respecte la langue du texte
- respecte le nombre de mots-cles demande

## Comparaison avec TF-IDF

La meilleure configuration TF-IDF connue sur `terrain` est :

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python -m openedition_scraper.nlp.main \
  --review terrain \
  --method tfidf \
  --input-mode title_subtitle_abstract_fulltext \
  --top-n 5 \
  --min-ngram 1 \
  --max-ngram 2 \
  --min-df 2 \
  --max-df 0.9 \
  --fuzzy-threshold 85
```

Le LLM doit etre compare a cette baseline.

Il ne faut pas regarder seulement le score.

Il faut aussi comparer :

- la qualite documentaire des mots-cles
- le nombre d'inventions
- la stabilite du JSON
- le temps d'execution

## Limites actuelles

Le pipeline LLM est utile, mais il reste experimental.

Ses limites principales sont :

- les petits modeles respectent parfois mal le JSON
- la qualite depend fortement du prompt
- envoyer trop de texte ralentit beaucoup le traitement
- les scores sur 10 articles ne suffisent pas pour conclure
- un LLM peut proposer des mots pertinents mais differents des mots-cles OpenEdition

Il faut donc tester progressivement :

1. `--limit 5`
2. `--limit 10`
3. `--limit 50`
4. corpus complet seulement si les sorties sont stables
