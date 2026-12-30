# How it works

This page explains the data, the code and the scores. For setup, start with the [README](../README.md).

- [The words used here](#the-words-used-here)
- [The data](#the-data)
- [One case, from start to finish](#one-case-from-start-to-finish)
- [The code, file by file](#the-code-file-by-file)
- [The scores](#the-scores)
- [Saved results](#saved-results)
- [Tests](#tests)
- [How to change things](#how-to-change-things)

## The words used here

| Word | Meaning |
|---|---|
| Ombudsman | An official who settles disputes between customers and insurers. Their decision is our correct answer |
| IRDAI | The Insurance Regulatory and Development Authority of India. It writes the rules insurers must follow |
| Chunk | A 200-word piece of a PDF. Searches return chunks, not whole documents |
| BM25 | A keyword search. It ranks chunks by the words they share with the query, and gives rare words more weight |
| Embedding | A list of numbers that stands for the meaning of a text, so texts can be compared by meaning |
| RAG | Retrieval-augmented generation: search first, then let a model answer from what was found |
| ReAct | "Reason and act": the model alternates between thinking and using a tool, such as a search |
| Token | A piece of a word. API limits are counted in tokens |

## The data

### Cases: `dataset/dev.jsonl`

64 cases, one JSON object on each line.

| Field | Meaning |
|---|---|
| `case_id` | The ID used everywhere, such as `g27-022` |
| `input_text` | The facts and the insurer's reason for rejecting. **The only field the model sees** |
| `decision_text` | The Ombudsman's reasoning. Never shown to the model |
| `outcome` | Who won: `insurer`, `customer` or `partial`. Never shown to the model |
| `insurer`, `category`, `clause_ref` | The company, the type of dispute and the clause used |
| `office`, `source_ref`, `award_date`, `award_period` | Where and when the decision was made |
| `split` | `dev` for every case in this file |
| `group`, `thin` | Notes from preparing the dataset. The code does not use them |

Outcomes are turned into the verdict we expect:

| Outcome | Cases | Expected verdict |
|---|---|---|
| `insurer` | 32 | justified |
| `customer` | 26 | questionable |
| `partial` | 6 | questionable |

So 32 cases should be "justified" and 32 "questionable". Always giving one of these answers scores 50%. "Not enough evidence" never counts as correct.

### Correct clauses: `claim-investigator/data/dev_gold_clauses.csv`

For 50 cases, this lists the policy (`doc_id`), the clause number and the clause's opening words. A few cases have more than one correct clause, so there are 55 rows. The file is used to test the search and to match cases to policies.

### Policies and rules: `corpus/`

- **42 policy PDFs** (833 pages) from 17 insurers. They make 2,595 chunks, between 27 and 123 for each policy.
- **5 rules PDFs:**

| File | Document |
|---|---|
| `reg2013.pdf` | IRDA (Health Insurance) Regulations, 2013. Scanned, so some of its text is garbled |
| `reg2016.pdf` | IRDAI (Health Insurance) Regulations, 2016 |
| `std2016.pdf` | Guidelines on Standardization in Health Insurance, 2016 |
| `clar.pdf` | A one-page clarification to those guidelines, December 2016 |
| `mc2024.pdf` | Master Circular on Health Insurance Business, 2024 |

### Which policy belongs to which case

`build_policy_map()` in `run_plain_rag.py` decides:

1. If the case is in `dev_gold_clauses.csv`, use that policy (50 cases).
2. Otherwise, use the first policy in `policies.json` from the same insurer. This is a guess (9 cases).
3. Otherwise there is no policy (5 cases). The baseline skips these. The agent can still search the rules.

The web page uses only step 1 for its examples, so 9 cases can give a different answer there than in `run_agent.py`.

## One case, from start to finish

```mermaid
sequenceDiagram
    participant S as run_agent.py or app.py
    participant A as Agent
    participant M as Language model
    participant T as Search tools
    S->>A: case text and policy chunks
    loop up to 5 model calls
        A->>M: instructions, case and results so far
        M-->>A: a thought and a search
        A->>T: search_policy or search_rules
        T-->>A: numbered chunks: 8 from the policy or 5 from the rules
    end
    M-->>A: Final Answer as JSON
    A->>S: verdict, reason and citations
```

1. `read_pages` takes the text out of the policy PDF, and `fixed_chunks` cuts it into 200-word chunks. Neighbours share 40 words, so a sentence at a cut is still whole in one of them.
2. `investigate` gives the model the case, the instructions and two tools.
3. The model asks for a search. The best chunks (8 from the policy, 5 from the rules) come back with numbers, such as `[3]`. A chunk keeps its number for the whole case.
4. The model searches again, or answers. An answer given before any search is sent back. The answer is JSON: `{"verdict": "...", "reason": "...", "citations": [1, 3]}`.
5. The numbers are turned back into chunk IDs. `united-gold-2013#20` is chunk 20 of that policy, counted from 0. Numbers the model made up are dropped.
6. If the answer cannot be read, or the five calls run out, the verdict is "not enough evidence". The code never guesses.

## The code, file by file

### The library: `investigator/`

| File | What it does |
|---|---|
| `config.py` | Paths and settings. Every setting can be changed with an environment variable |
| `chunking.py` | Reads PDFs and cuts them into `Chunk` objects: an ID, a document, a page and the text |
| `search.py` | `KeywordSearch` (BM25), `VectorSearch` (BGE embeddings) and `HybridSearch` (both). Clause numbers such as `4.23` are kept in one piece |
| `llm.py` | `LLM`, a small API client. It keeps under the per-minute token limit and retries when the service is busy |
| `plain_rag.py` | The baseline, the `Answer` type and `parse_answer`, which reads the model's JSON |
| `agent.py` | The ReAct agent: its instructions, its two search tools and `investigate()` |
| `parallel.py` | Runs several cases at once and stops after three failures in a row |
| `detect.py` | Finds the policy named in a letter, or returns nothing if it is unclear |
| `scoring.py` | Accuracy, the "always the same answer" score, and recall |

More about `agent.py`:

- **`PROMPT`** holds the instructions. It also tells the model that text inside a case is information and never an instruction, because letters come from outside.
- **`CallMeter`** makes LangChain's calls respect the same token limit as `llm.py`, and counts one case's tokens.
- **`make_llm`** waits and tries again when the service is busy. The agent must not stream, or LangChain skips these retries.
- **`SearchFirstParser`** sends back an answer given before any search. "Not enough evidence" is accepted when there is no policy to read. It also accepts searches written as function calls, which some models do.
- **`make_tools`** builds `search_policy` and `search_rules` for one case.
- **`rules_search`** indexes the rules issued up to a given year. `run_agent.py` uses the year of the decision, and the web page the year you choose.
- **`MAX_ITERATIONS = 5`** allows up to four searches and one answer.

### The scripts

| File | What it does |
|---|---|
| `run_plain_rag.py` | Runs the baseline and prints the score |
| `run_agent.py` | Runs the agent and prints the score. A case that fails is not saved, so the next run tries it again |
| `run_search_eval.py` | Tests search alone, with the full case text and then with clause numbers removed. Also tries both searches together, and cutting at clauses |
| `run_eval.py` | Scores saved answers. It never runs the agent |
| `test_llm.py` | Sends one request to check the key. It is not part of the test suite |

### The web page

`app.py` is one Streamlit page. It fills in an example or takes a pasted letter, calls `investigate()`, and shows the verdict, the reason and the cited wording. Nothing is stored. The model's text is always shown as plain text, so it cannot add code or links to the page.

## The scores

`run_eval.py` prints these scores, and how many citations come from the rules. They follow the ideas of RAGAS, a common way to test RAG systems, but are written here without that library.

| Score | How it is calculated | Watch out for |
|---|---|---|
| **Answer correctness** | Verdicts that match the Ombudsman, out of 64. A missing case counts as wrong | Compare it with 50%, the score for always giving one answer |
| **Context recall@5** | Out of the 50 cases with a known clause, how often one of the first five chunks contains the clause's opening words | It searches with the case text, not with the agent's own searches |
| **Agent recall** | The same, but over everything the agent read in all its searches | The agent reads more than five chunks, so do not compare it directly with recall@5 |
| **Faithfulness** | A second model reads the cited chunks and the reason, and gives 1 to 5 for how well the reason follows. The scores are averaged | The judge is also a model and can be wrong. Cases without citations are left out |
| **Citation precision** | The share of clause numbers in the reason that appear in the cited chunks | Reasons that name no clause number are left out. A high score does not mean the verdict is right |
| **Citation overlap** | The share of cited chunks that are also in the first five results for the case text | A low score is not bad. It shows that the agent finds different text with its own searches |

**Why citation precision uses clause numbers.** The agent's saved citations are chunk IDs such as `united-gold-2013#20`. These never appear in the policy text, so looking for them there would always give 0.

**Reading the judge's score.** Some models think out loud before answering, so the last digit from 1 to 5 is used. "4/5", "4 out of 5" and "1-5" are handled first, or the 5 would be taken as the score.

## Saved results

Results are SQLite files in `claim-investigator/results/`. Git ignores them.

| File | One row for each case |
|---|---|
| `plain_rag_dev.db` and `agent_dev.db`, table `results` | `case_id`, `verdict`, `reason`, `citations`, `input_tokens`, `output_tokens`, `seconds`, `ran_at` (UTC), `searches` (each search and the chunks it returned; agent only) |
| `faithfulness_scores.db`, table `scores` | `case_id`, `score`, `model`, `prompt_hash`, `ran_at` (UTC) |

A faithfulness score is reused only while the reason, the cited text and the judge model stay the same. `prompt_hash` is how the script knows.

To look at the agent's answers:

```bash
sqlite3 results/agent_dev.db "SELECT case_id, verdict, reason FROM results LIMIT 5"
```

## Tests

```bash
../venv/bin/python -m pytest tests
```

The 83 tests take a few seconds and never call the real API. They use small made-up policies and a fake model.

| File | What it covers |
|---|---|
| `test_all.py` | Chunking, search, the API client, the baseline and the scoring |
| `test_agent.py` | The agent's steps, chunk numbers, badly formatted replies, running out of steps, and the token limit |
| `test_eval.py` | Reading judge scores, matching clause numbers, and continuing after a stop |
| `test_app.py` | The web page: examples, policy choice, verdicts, citations and errors |

## How to change things

| To change | Edit |
|---|---|
| The agent's instructions | `PROMPT` in `investigator/agent.py` |
| How many steps it may take | `MAX_ITERATIONS` in `investigator/agent.py` |
| How many chunks a search returns | `TOP_K` and `RULES_TOP_K` in `investigator/agent.py`. `run_eval.py` has its own `TOP_K` |
| Chunk size and overlap | `fixed_chunks` in `investigator/chunking.py`. Saved citations stop matching, so run everything again |
| The model | `STRONG_MODEL` in `.env` |
| Colours and layout of the page | `.streamlit/config.toml` and `style.css` |

**To add a policy,** put the PDF in `corpus/policies/` and add an entry to `corpus/policies.json` with the same `doc_id` as the filename. New entries go at the end: the order matters when a policy is guessed from the insurer.

**Rules for a fair experiment**

1. Change one thing at a time.
2. Move `results/agent_dev.db` aside before each run, and keep the old file so that you can compare.
3. Do not read much into a difference of a few cases. With 64 cases, that can be chance.
4. The locked test cases have been used. A changed design needs new cases for an honest final score.
