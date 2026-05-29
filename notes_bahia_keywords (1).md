---
marp: true
theme: default
paginate: true
---

NE pâs trouver de doublon est le but, 
Titre, introduction , conclusion donc dernier et premier paragraphe
Distance semantique, introduction et conclusion.
Calcule valeur sementique,
Demander a l'ia comment il choisit les mots clé,
Faire des mots clé avec l'ideologie, 

Selecteur de mots clé, 10 mais on choisit dedans pour les editeur.
UNESCO Notaire, berose, teosorus.
Demander a tout va. 
ISTEX

# Constat initial

- Un système d’extraction de mots-clés basé sur LLM fonctionne correctement  
- Comparaison avec mots-clés humains  
- Résultat surprenant :

> Le **full text n'améliore pas significativement** le recouvrement  
> par rapport à **titre + résumé**

---

# Question centrale

Qu’est-ce qui préside réellement au choix d’un mot-clé ?
- Est-ce une propriété du texte ?
- Une projection de l’auteur ?
- Une convention disciplinaire ?
- Une stratégie de visibilité ?

-> Probablement un peu de tout cela ... 

---

# Hypothèse principale

Les mots-clés ne sont pas :

> un simple résumé lexical du texte

Mais plutôt :

> un **acte éditorial et interprétatif**

---

# Rôle du résumé

Le résumé est :

- déjà une **interprétation condensée**
- une **mise en forme normalisée du sens**
- une **interface entre texte et indexation**

-> Les mots-clés s’alignent bien sur cette couche

---

# Le full text n’aide pas ... 

Le full text contient :

- développements
- exemples
- citations
- nuances
- digressions

-> bruit informationnel pour l’extraction

---

# Zones informatives ? 

Les mots-clés dérivent-ils plus de certaines parties du texte que d’autres ?

- Titre
- Résumé
- Introduction
- Conclusion

-> par rapport à l’ensemble du texte ? 

---

# Nature des mots-clés

Un mot-clé sert à :

- décrire
- cadrer
- positionner
- rendre découvrable

---

# Rôle des mots-clés

Les résultats avec le LLM restent relativement bas : 

> Le mot-clé indexe moins **ce que dit le texte**  
> que **ce que l’auteur / l'éditeur veut en faire**

---

# Peut-on mesurer la pertinence d’un mot-clé ?

-> Questionnement issu des premiers résultats : peut-on évaluer la pertinence d’un mot-clé par rapport au texte ?
-> Oui, via différentes notions de "proximité"

---

# 1. Proximité sémantique (embeddings)

Comparer :

- mot-clé
- résumé
- texte

Avec :

- embeddings
- similarité cosinus

---

# Exemple

Texte : mobilités savantes  
Mot-clé : "circulation transnationale"

-> Pas forcément présent lexicalement  
-> mais proche sémantiquement

---

# 2. Proximité thématique

- Modélisation de thèmes (topics)
- Clustering sémantique

-> Le mot-clé correspond-il :

- à un thème dominant ?
- secondaire ?
- externe ?

---

# 3. Proximité ontologique

Le mot-clé peut appartenir à un réseau conceptuel

Exemple :

- "genre"
- "intersectionnalité"
- "postcolonial"

-> Relation indirecte au texte
-> Ontologie ? Thésaurus ? Réseau de concepts ?

---

# 4. Proximité disciplinaire

Le mot-clé peut signaler :

- une école
- un courant
- une communauté

-> indépendamment du contenu explicite

---

# 5. Proximité pragmatique

Le mot-clé sert à :

- être trouvé
- s’inscrire dans un débat
- rejoindre un champ

-> logique de visibilité

---

# Vers un score de pertinence multi-critères ?

Pour chaque mot-clé k : on cherche un score de pertinence P(k) qui combine les différentes proximités évoquées. 

---

- Score 1 — Lexical (titre + résumé)
- Score 2 — Sémantique (embeddings résumé + passages du texte)
- Score 3 — Structurel (présence dans les zones clés, introduction, conclusion, ...)
- Score 4 — Bibliographique (alignement avec auteurs cités, corpus voisin)
- Score 5 - Disciplinaire (fréquence dans la revue, le champ, les réseaux)
- Score 6 - Ontologique (proximité avec des concepts clés du domaine)
- Score N - ... 

---

# Typologie des mots-clés

- Type 1 — Extractifs (présents dans le texte : "archives coloniales")
- Type 2 — Reformulatifs (paraphrasent le texte : "circulation des savoirs" pour "voyages savants")
- Type 3 — Théoriques (cadres conceptuels : intersectionnalité, postcolonial studies, ...)
- Type 4 — Stratégiques (visibilité / indexation : humanités numériques, postcolonial studies, ...)

---

# Autre option (plus analytique, plus radicale ;)

-> Tous les mots-clés ne sont pas "explicables" par le texte

Plus un mot-clé est éloigné du texte :

->  plus il est :

- interprétatif
- stratégique
- disciplinaire

-> On chercher à vérifier si la distance entre le mot-clé et le texte est une variable explicative (**original, non ?**)

---

# Formalisation possible

Définir :

D(mot-clé, article)

avec :

- distance lexicale
- distance sémantique
- distance disciplinaire
- distance citationnelle
- distance ontologique
- ...

---

# Objectif

Classer les mots-clés selon leur nature :

- proches du texte
- proches du champ
- proches des réseaux scientifiques
- éloignés de tout

---

# Résultat attendu


> comprendre les choix d’indexation des auteurs et éditeurs

-> Les mots-clés ne sont pas des "résumés" du texte, mais des "interprétations" du texte (et des opérateurs de positionnement, dans le champ, les réseaux, les débats, la mode disciplinaire, ...)

> établir une stratégie de génération de mots-clés pertinente (pas uniquement fondée sur le texte)

> Eviter l'effet "IA à la con" ... 






