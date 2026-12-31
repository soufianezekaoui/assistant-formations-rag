# Assistant Formations (RAG)

Un assistant qui répond en français à des questions sur un **catalogue fictif de 10 formations**, en citant ses sources. Quand l'information n'est pas dans le catalogue, il le dit.

**Il fonctionne sans clé API** : sans LLM, il cite le meilleur passage du catalogue. Avec un LLM (Ollama en local, par exemple), il rédige la réponse.

![Aperçu de l'application](docs/demo.png)

## Démarrage rapide

Prérequis : Python 3.10 ou plus.

```bash
git clone <URL_DU_DEPOT>
cd assistant-formations-rag

python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -e ".[dev]"

streamlit run app.py
```

Ou dans le terminal :

```bash
python -m formation_rag "Combien coûte la formation Docker ?"
```

### Ajouter un LLM local (facultatif)

```bash
ollama pull mistral
cp .env.example .env             # Windows : copy .env.example .env
```

Dans `.env`, renseigner `LLM_BASE_URL=http://localhost:11434/v1`. Tout service compatible avec l'API OpenAI convient. Le fichier `.env` est ignoré par Git : **aucune clé n'est publiée**.

## Architecture

![Architecture](docs/architecture.png)

| Étape | Fichier | Rôle |
|---|---|---|
| Parsing | `parsing.py` | Lit l'`<article>` de chaque page HTML, sans menu ni pied de page |
| Découpage | `chunking.py` | Crée un chunk par section, avec le titre de la formation |
| Recherche | `retrieval.py` | Classe les chunks et détecte les questions hors sujet |
| Génération | `generation.py` | Construit le prompt et appelle le LLM, ou cite le passage |
| Pipeline | `assistant.py` | Relie les étapes et gère les pannes du LLM |

## Choix techniques

- **Découpage par section.** Une question porte presque toujours sur une section (prix, prérequis, programme). Au-delà de 600 caractères, une section est coupée entre deux phrases, avec une phrase de recouvrement.
- **Un chunk « vue d'ensemble ».** Il liste les 10 formations et permet de répondre à « Quelle est la moins chère ? ».
- **BM25 par défaut.** Le corpus est petit et riche en termes exacts (Docker, SQL, DAX). La recherche est rapide, explicable et ne télécharge aucun modèle. Un dictionnaire de synonymes et une correction des fautes de frappe la complètent.
- **Embeddings en option.** `pip install -e ".[dense]"`, puis `RETRIEVER=dense` ou `hybrid`. Le modèle multilingue s'exécute en local.
- **Pas de base vectorielle ni de LangChain.** Pour 71 chunks, un index en mémoire suffit et le code reste lisible.
- **Contre les hallucinations.** Une question hors sujet est refusée avant l'appel au LLM. Le prompt limite la réponse aux extraits et demande de les citer.

## Évaluation

```bash
python evaluation/evaluate.py --verbose
```

47 questions avec réponse attendue, dont 13 hors sujet. *Hit@k* : le bon chunk est dans les k premiers résultats. *MRR* : moyenne de 1 / rang du bon chunk.

| Questions (BM25) | Hit@1 | Hit@4 | MRR | Questions valides acceptées | Hors sujet refusées |
|---|---|---|---|---|---|
| Développement (30) | 82 % | 100 % | 0,90 | 100 % | 100 % |
| Test, premier passage (17) | 58 % | 83 % | 0,69 | 83 % | 80 % |
| Test, après corrections (17) | 75 % | 92 % | 0,83 | 92 % | 80 % |

Le **premier passage** est la mesure la plus honnête : ces questions n'avaient jamais servi au réglage. Il a révélé des mots mal compris (« ville », « la plus longue »), corrigés ensuite. La dernière ligne n'est donc plus une mesure indépendante.

L'évaluation porte sur la recherche, pas sur la rédaction du LLM. Pour mesurer aussi les embeddings : `python evaluation/evaluate.py --dense`.

## Tests

```bash
pytest
ruff check .
```

35 tests couvrent le parsing, le découpage, la recherche, les refus, les pannes du LLM et l'interface. Un seuil de qualité fait échouer la CI si la recherche régresse. Aucun test n'a besoin d'Internet ni d'une clé.

## Limites et suites possibles

- Une question hors sujet qui partage des mots avec le catalogue peut passer (« Combien d'habitants y a-t-il à Paris ? »).
- Les formulations très éloignées du catalogue sont mal comprises par BM25 (« Je n'ai jamais codé, par quoi commencer ? »).
- Chaque question est indépendante : pas de mémoire de conversation.
- Suites : comparer les embeddings, évaluer la fidélité des réponses du LLM, élargir le jeu de test avec de vraies questions.

## Données

Le catalogue (`data/catalogue/`) et l'Académie Novéa sont entièrement fictifs. Pour ajouter une formation, copier une page HTML et modifier son contenu.
