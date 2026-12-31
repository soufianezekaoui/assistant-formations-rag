# Training Catalogue Assistant (RAG)

An assistant that answers questions about a **fictional catalogue of 10 training courses** and cites its sources. When the information is not in the catalogue, it says so.

**It works without an API key.** Without an LLM, it quotes the best chunk of the catalogue. With an LLM (for example Ollama, running locally), it writes the answer.

> The catalogue, the questions and the answers are in French. The code and this documentation are in English.

![Application screenshot](docs/demo.png)

## Quick start

Requirement: Python 3.10 or later.

```bash
git clone https://github.com/soufianezekaoui/assistant-formations-rag.git
cd assistant-formations-rag

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

streamlit run app.py
```

Or from the terminal:

```bash
python -m formation_rag "Combien coûte la formation Docker ?"
```

### Add a local LLM (optional)

```bash
ollama pull mistral
cp .env.example .env             # Windows: copy .env.example .env
```

### Run with Docker

```bash
docker compose up --build
```

Then open http://localhost:8501. To add a local LLM (Mistral on Ollama):

```bash
docker compose -f compose.yaml -f compose.llm.yaml up --build
```

In `.env`, set `LLM_BASE_URL=http://localhost:11434/v1`. Any service compatible with the OpenAI API works. Git ignores the `.env` file, so **no key is published**.

## Architecture

![RAG architecture: indexing, Retriever and Generator](docs/architecture.png)

1. **Indexing** runs once, at startup. It parses the HTML pages, splits them into chunks and builds the index.
2. The **Retriever** cleans the question, searches the index and keeps the top 4 chunks. It then checks that the question is covered by the catalogue.
3. The **Generator** receives the question and the chunks **only if this check passes**. It builds the prompt, calls the LLM and returns the answer with its sources. If there is no LLM, or if it fails, it quotes the best chunk.

| Part      | File            | Role                                                                |
|-----------|-----------------|---------------------------------------------------------------------|
| Parsing   | `parsing.py`    | Reads the `<article>` of each HTML page, without the menu or footer |
| Chunking  | `chunking.py`   | Creates one chunk per section, with the course title                |
| Retriever | `retrieval.py`  | Ranks the chunks and detects out-of-scope questions                 |
| Generator | `generation.py` | Builds the prompt and calls the LLM, or quotes the best chunk       |
| Pipeline  | `assistant.py`  | Connects the Retriever to the Generator and handles LLM failures    |

The Python files are in `src/formation_rag/`.

## Technical choices

- **Chunking by section.** A question is almost always about one section (price, prerequisites, programme). A section longer than 600 characters is split between two sentences, with one sentence of overlap.
- **One overview chunk.** It lists all 10 courses, to answer questions such as "Which course is the cheapest?".
- **BM25 by default.** The corpus is small and full of exact terms (Docker, SQL, DAX). Keyword search is fast, easy to explain and needs no model download. A synonym dictionary and typo correction complete it.
- **Optional embeddings.** Run `pip install -e ".[dense]"`, then set `RETRIEVER=dense` or `RETRIEVER=hybrid`. The multilingual model runs locally.
- **No vector database or LangChain.** For 71 chunks, an in-memory index is enough and the code stays readable.
- **Limiting hallucinations.** Out-of-scope questions are refused before the LLM is called. The prompt restricts the answer to the retrieved chunks and asks the LLM to cite them.

## Evaluation

```bash
python evaluation/evaluate.py --verbose
```

The set contains 47 questions with a known answer, including 13 out-of-scope questions. *Hit@k*: the right chunk is in the first k results. *MRR*: the average of 1 / rank of the right chunk.

| Questions (BM25)       | Hit@1 | Hit@4| MRR  | Valid questions accepted | Out-of-scope refused |
|------------------------|-------|------|------|--------------------------|----------------------|
| Development (30)       | 82%   | 100% | 0.90 | 100%                     | 100%                 |
| Test, first run (17)   | 58%   | 83%  | 0.69 | 83%                      | 80%                  |
| Test, after fixes (17) | 75%   | 92%  | 0.83 | 92%                      | 80%                  |

The **first run** is the most honest measure, because these questions had never been used for tuning. It revealed words that were not understood ("ville", "la plus longue"), which were then fixed. The last row is therefore no longer an independent measure.

This evaluation covers the Retriever, not the text written by the LLM. To measure the embeddings as well, run `python evaluation/evaluate.py --dense`.

## Tests

```bash
pytest
ruff check .
```

35 tests cover parsing, chunking, retrieval, refusals, LLM failures and the web interface. A quality threshold makes the CI fail if retrieval gets worse. No test needs an API key or Internet access.

## Limitations and next steps

- An out-of-scope question that shares words with the catalogue can be accepted ("Combien d'habitants y a-t-il à Paris ?").
- BM25 struggles with wording far from the catalogue ("Je n'ai jamais codé, par quoi commencer ?").
- Each question is independent: there is no conversation memory.
- Next steps: compare the embeddings, evaluate how faithful the LLM answers are, and add real user questions to the test set.

## Data

The catalogue (`data/catalogue/`) and the "Académie Novéa" school are entirely fictional. To add a course, copy an HTML page and edit its content.

## 👨‍💻 Auteur

**Soufiane ZEKAOUI**
- GitHub: [soufianezekaoui](https://github.com/soufianezekaoui)
- LinkedIn: [Soufiane Zekaoui](https://linkedin.com/in/soufiane-zekaoui-445b1b352/)
- Portfolio: [My-Personal-Website](https://soufianezekaoui.github.io/my_soufianeze_portfolio/)

<div align="center">

**Made with ❤️ and RAG**

⭐ Star this repo if you found it helpful!

</div>
