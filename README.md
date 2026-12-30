# Claim Investigator

[![Tests](https://github.com/SapD08/claim-investigator/actions/workflows/tests.yml/badge.svg)](https://github.com/SapD08/claim-investigator/actions/workflows/tests.yml)
![Python 3.14](https://img.shields.io/badge/python-3.14-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Was this health insurance claim rejected fairly?**

Claim Investigator is an AI agent that checks rejected Indian health insurance claims. You give it the rejection letter and the policy. It looks up the clause the insurer relied on, compares it with the facts, and gives a verdict with its reason and the exact policy wording behind it.

![A finished investigation: the claim on the left, the verdict, reason and citation on the right](docs/result.png)

> **For information only.** This is a learning and research project, not legal advice, and it is often wrong. See [Results](#results).

### At a glance

| | |
|---|---|
| **What it does** | Reads a rejection, searches the policy and the regulator's rules, and gives a verdict with citations |
| **How** | A ReAct agent (a language model that chooses its own searches) over 42 real policies and 5 sets of rules |
| **How it is checked** | Against 99 real cases already decided by India's Insurance Ombudsman |
| **Result on 35 unseen cases** | **23 correct (65.7%)**. Always giving the same answer gets 19 (54.3%) |
| **Result on 64 development cases** | **36 correct (56.2%)**. A simpler system without an agent gets 21 (32.8%) |
| **Built with** | Python, LangChain, BM25 search, Gemini, Streamlit, SQLite |

## Contents

**Understand it:** [The problem](#the-problem) · [What it does](#what-it-does) · [A worked example](#a-worked-example) · [How it works](#how-it-works) · [The data](#the-data)

**Use it:** [Run it yourself](#run-it-yourself) · [Use it from Python](#use-it-from-python) · [All the commands](#all-the-commands) · [Settings](#settings) · [Problems and fixes](#problems-and-fixes)

**Judge it:** [How it is tested](#how-it-is-tested) · [Results](#results) · [What was tried](#what-was-tried) · [Known limits](#known-limits)

**Work on it:** [Design choices](#design-choices) · [What is in this repository](#what-is-in-this-repository) · [Reliability](#reliability) · [Privacy and security](#privacy-and-security) · [What is next](#what-is-next) · [Words used here](#words-used-here)

Two longer documents go deeper:

- **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)** explains every file, the data and each score.
- **[docs/PROGRESS.md](docs/PROGRESS.md)** is the log of what was built, tried and decided.

## The problem

When an Indian health insurer rejects a claim, its letter usually quotes a clause number, such as "rejected under Clause 2.3". To know whether that is fair, the customer has to:

1. find that clause in a long policy document,
2. check whether an exception or a definition elsewhere changes its meaning,
3. know which rules of the regulator, IRDAI, applied at the time.

Customers who disagree can go to the **Insurance Ombudsman**, an official who settles such disputes for free. Those decisions are public. That makes this a good test for AI: the documents are real, the question matters, and **an official answer exists to compare with**.

This project asks: *can an AI agent read the same documents and reach the same decision as the Ombudsman?*

## What it does

The answer is always one of three verdicts:

| Verdict | Meaning |
|---|---|
| **Questionable** | The policy wording does not clearly support the rejection, or the insurer has not shown the facts it relies on |
| **Justified** | The policy wording and the facts support the rejection |
| **Not enough evidence** | The case and the documents do not contain what is needed to decide |

Main features:

- **It shows its evidence.** Verdicts come with the policy wording and its page number. Citations the model makes up are removed.
- **It must search before it answers,** so a verdict cannot rest on what the model remembers.
- **It says so when it does not know.** If a reply cannot be read or a policy is missing, the code never guesses a verdict.
- **It respects time.** Rules issued after the year of the case are left out.
- **It can find the policy in the letter,** when the letter clearly names the insurer and product.
- **It is measured.** Every part has a score: the search, the citations, the reasoning and the verdict.

## A worked example

This is development case `g27-026`, the one in the picture above.

**1. The letter.** A man had an eye injection (Avastin) and went home the same day. The insurer rejected the claim "under Clause No. 2.3 of the policy".

**2. The agent searches.** It chooses its own query: `search_policy("Clause 2.3")`. Eight numbered extracts come back from that customer's policy.

**3. It reads.** Clause 2.3 asks for at least 24 hours in hospital, but it lists exceptions, and eye surgery is one of them.

**4. It answers** in a fixed format:

```json
{"verdict": "questionable",
 "reason": "While Clause 2.3 generally requires a 24-hour hospitalization, it provides an exception for specific day-care procedures. The list of exceptions includes 'Eye Surgery' ...",
 "citations": [2]}
```

**5. The code checks the answer.** Extract 2 was really shown to the agent, so it is shown as a citation to page 2 of the policy.

**6. The score.** The Ombudsman decided for the customer, so "questionable" is correct.

## How it works

The project answers each case in two ways, so that they can be compared:

| | Plain RAG (the baseline) | ReAct agent (the main system) |
|---|---|---|
| Who chooses the search | Nobody: the whole case text is the query | The model writes its own queries |
| Number of searches | Always one | One to four |
| What it can search | The policy | The policy and the IRDAI rules |
| Average use for one case | about 1,700 tokens in, 90 out | about 3,800 tokens in, 220 out |
| Typical model time for one case | about 1 second | about 3 seconds |

RAG means "retrieval-augmented generation": search the documents first, then let a language model answer from what was found. ReAct means "reason and act": the model thinks, uses a tool, reads the result, and repeats.

```mermaid
flowchart TD
    A["Rejection letter"] --> C["ReAct agent<br/>up to 5 model calls"]
    B["Policy PDF"] --> D["Cut into 200-word pieces"]
    R["5 IRDAI rules PDFs"] --> E["Cut into 200-word pieces,<br/>leave out later years"]
    C -- "search_policy" --> D
    C -- "search_rules" --> E
    D -- "best 8 pieces" --> C
    E -- "best 5 pieces" --> C
    C --> V{"Has it read<br/>anything yet?"}
    V -- "No: search first" --> C
    V -- "Yes" --> F["Check the answer:<br/>verdict, reason, citations"]
    F --> G["Web page: app.py"]
    F --> H["Saved results: run_agent.py"]
    H --> I["Scores: run_eval.py"]
```

**Step by step**

1. **Read.** PyMuPDF takes the text out of the PDF. It is cut into pieces of 200 words. Neighbours share 40 words, so a sentence at a cut stays whole in one of them.
2. **Search.** BM25 ranks the pieces by the words they share with the query. Clause numbers such as `4.23` are kept in one piece, so they can be searched for.
3. **Decide.** The agent has at most five model calls: up to four searches and one answer.
4. **Check.** The answer must be readable JSON with one of the three verdicts. Citation numbers that were never shown to the agent are dropped.
5. **Save.** The verdict, reason, citations, searches, token use and time go into a SQLite file.

**The technology**

| Part | Tool | Why |
|---|---|---|
| Language model | Gemini 3.1 Flash-Lite | Fast, and works through an OpenAI-style API, so it can be swapped |
| Judge for the reasoning score | Gemini 3.5 Flash-Lite | A different model from the one being judged |
| Agent | LangChain (`langchain-classic`) | A standard ReAct agent without extra frameworks |
| Search | `rank-bm25` | Beat meaning-based search in the tests below |
| Meaning-based search, for comparison | `sentence-transformers` with BGE | A common, small embedding model |
| PDF reading | PyMuPDF | |
| Web page | Streamlit | |
| Storage | SQLite | One file, nothing to install |
| Tests | pytest and GitHub Actions | |

## The data

| Data | Amount | Where |
|---|---|---|
| Health policies | 42 PDFs, 833 pages, from 17 insurers | `corpus/policies/` |
| IRDAI rules | 5 PDFs, from 2013 to 2024 | `corpus/rules/` |
| Development cases | 64, with the Ombudsman's decision | `dataset/dev.jsonl` |
| Locked test cases | 35 | Not in this repository |
| Correct clauses | For 50 of the 64 development cases | `claim-investigator/data/` |

- The cases were decided between 2014 and 2017. Personal details are masked.
- **The model sees only the facts and the insurer's reason.** It never sees the decision.
- If the Ombudsman decided for the insurer, the correct verdict is "justified". If they decided for the customer, fully or in part, it is "questionable".
- The development cases are split evenly, 32 and 32. "Not enough evidence" never counts as correct.

## Run it yourself

You need Python (built and tested on **3.14**), Git, and an API key from [Google AI Studio](https://aistudio.google.com/apikey). The download is about 90 MB because the policy PDFs are included. If billing is turned on for your key, runs can cost money.

**1. Get the code and install the packages** (macOS or Linux)

```bash
git clone https://github.com/SapD08/claim-investigator.git
cd claim-investigator
python3 -m venv venv
venv/bin/pip install -r claim-investigator/requirements.txt
```

On Linux without a graphics card, run this before the last command. It saves several GB:

```bash
venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**2. Add your API key**

```bash
cd claim-investigator
cp .env.example .env
```

Open `.env` in an editor and put your key after `LLM_API_KEY=`. Git ignores this file. Never commit your key or send it to anyone.

**3. Load the settings.** Do this once in every new terminal, because the scripts do not read `.env` themselves:

```bash
set -a; source .env; set +a
```

**4. Check that the model answers**

```bash
../venv/bin/python test_llm.py
```

**5. Open the web page**

```bash
../venv/bin/streamlit run app.py --server.address localhost
```

Choose an example case, press **Investigate**, and wait. It usually takes a few seconds, or a few minutes when Google's service is busy. Keep `--server.address localhost`: the page has no login, and without it other devices on your network could use your API key's quota.

Run every command from the inner `claim-investigator/` folder, or the page loses its styling.

<details>
<summary><b>Windows (PowerShell)</b></summary>

These are the same steps for PowerShell. They have not been tested on Windows yet.

```powershell
git clone https://github.com/SapD08/claim-investigator.git
cd claim-investigator
python -m venv venv
venv\Scripts\pip install -r claim-investigator\requirements.txt
cd claim-investigator
$env:PYTHONUTF8 = "1"
$env:DATA_DIR = ".."
$env:LLM_API_KEY = "<your-key>"
..\venv\Scripts\python test_llm.py
..\venv\Scripts\streamlit run app.py --server.address localhost
```

</details>

## Use it from Python

Run this from the inner `claim-investigator/` folder, with the settings loaded:

```python
from investigator.agent import investigate
from investigator.chunking import fixed_chunks, read_pages
from investigator.config import POLICY_DIR

policy = "oriental-mediclaim-2013"
chunks = fixed_chunks(policy, read_pages(POLICY_DIR / f"{policy}.pdf"))

answer = investigate("The claim was rejected under Clause 2.3 because ...", chunks, year=2017)
print(answer.verdict)      # "questionable", "justified" or "not enough evidence"
print(answer.reason)
print(answer.citations)    # such as ["oriental-mediclaim-2013#6"]
print(answer.searches)     # what it searched for, and what came back
```

`year` is optional. With it, rules issued later are left out.

## All the commands

Run these from the inner `claim-investigator/` folder after loading the settings (step 3).

| Command | What it does | Uses the API? |
|---|---|---|
| `../venv/bin/python -m pytest tests` | Runs all 83 tests, in a few seconds | No |
| `../venv/bin/python run_search_eval.py keyword` | Scores the keyword search | No |
| `../venv/bin/python run_search_eval.py vector` | Scores the meaning-based search. Downloads a small model the first time | No |
| `../venv/bin/python run_search_eval.py hybrid` | Scores both searches together | No |
| `../venv/bin/python run_search_eval.py keyword --clauses` | The same, with policies cut at clauses | No |
| `../venv/bin/python test_llm.py` | Sends one tiny request | Yes |
| `../venv/bin/python run_plain_rag.py` | Runs the baseline on all 64 cases | Yes |
| `../venv/bin/python run_agent.py --limit 5` | Tries the agent on 5 cases | Yes |
| `../venv/bin/python run_agent.py` | Runs the agent on all 64 cases, in 10 to 25 minutes | Yes |
| `../venv/bin/python run_eval.py` | Scores the saved agent answers. Run the agent first | Only for faithfulness |
| `../venv/bin/python run_agent.py --locked` | Ran the 35 locked cases, once. Needs a file that is not in this repository | Yes |
| `../venv/bin/streamlit run app.py --server.address localhost` | Opens the web page | When you press Investigate |

The usual order for an experiment:

```mermaid
flowchart LR
    A["Change the code"] --> B["Run the tests"]
    B --> C["Move the old<br/>agent_dev.db aside"]
    C --> D["run_agent.py"]
    D --> E["run_eval.py"]
    E --> F["Compare the scores"]
```

Results are saved in `results/`, one case at a time. **If a run stops, start it again and it continues where it left off.** For the same reason, move or rename `results/agent_dev.db` before testing a change, or every finished case will be skipped.

## Settings

Every setting is an environment variable with a default in `investigator/config.py`.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_API_KEY` | none | Your Google AI Studio key |
| `DATA_DIR` | `/mnt/project-files` | The folder that holds `corpus/` and `dataset/`. **Set it to `..`**, as `.env.example` does |
| `STRONG_MODEL` | `gemini-3.1-flash-lite` | The model that decides cases |
| `SMALL_MODEL` | `gemini-3.5-flash-lite` | The model that scores faithfulness |
| `LLM_BASE_URL` | Google AI Studio | Any API that works like OpenAI's |
| `TOKENS_PER_MINUTE` | `15000` | The scripts wait when they would go over this |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Used only by the meaning-based search |
| `MAX_ATTEMPTS` | `8` | How often one agent call is tried while the service is busy. Use `25` for a long run on a bad day |
| `INDEX_DIR` | `index/` | Where that search saves its vectors |

## Problems and fixes

| What you see | What to do |
|---|---|
| `LLM_API_KEY is not set` | Load the settings again (step 3). Each new terminal needs it |
| `No such file or directory: /mnt/project-files/...` or "No policy PDFs found" | `DATA_DIR` is not set. Load the settings, or put `DATA_DIR=..` before the command |
| Error `503` | Google's service is overloaded. The scripts already wait and retry. If they still give up, run the same command again, with `MAX_ATTEMPTS=25` before it |
| Error `429` | You reached a usage limit. Wait a minute. If it continues, you may have reached the daily limit |
| `run_agent.py` says `to run: 0` | Every case is already saved. Move `results/agent_dev.db` aside to start again |
| `run_eval.py` says `agent_dev.db not found` | Run `run_agent.py` first |
| The page looks plain | Start it from the inner `claim-investigator/` folder |

## How it is tested

**Two sets of cases.** The 64 development cases were used while building. Choices made while looking at them can make their score look better than it is. So 35 more cases were locked away, and run **once**, after the design was final.

**Two things to beat.** A score means little alone, so the agent is compared with plain RAG, and with always answering "questionable".

**A score for each part**, so that it is clear where mistakes come from:

| Question | Score |
|---|---|
| Is the verdict right? | Answer correctness |
| Did the agent read the right clause? | Agent recall |
| How good is one simple search? | Recall@5 |
| Does the reason follow from the cited text? | Faithfulness, judged by a second model |
| Are the clause numbers in the reason real? | Citation precision |

[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#the-scores) explains how each one is calculated.

**The code** has 83 automatic tests. They take a few seconds, need no API key, and run on GitHub after every push.

## Results

All scores use `gemini-3.1-flash-lite` and were measured on 30 December 2026.

**The 35 locked test cases**, run once

| Approach | Correct | "Not enough evidence" |
|---|---|---|
| Always answering "questionable" | 19/35 (54.3%) | 0 |
| **ReAct agent** | **23/35 (65.7%)** | 5 |

**The 64 development cases**

| Approach | Correct | "Not enough evidence" |
|---|---|---|
| Plain RAG | 21/64 (32.8%) | 24 |
| Always answering "questionable" | 32/64 (50.0%) | 0 |
| **ReAct agent** | **36/64 (56.2%)** | 9 |

Plain RAG skips the 5 cases that have no policy, and they count as wrong. It was not run on the locked cases.

**What these numbers show**

- **The agent is clearly better than plain RAG.** 18 development cases were right only with the agent, and 3 only with plain RAG.
- **It is not proven to be better than always giving the same answer.** It leads by 4 cases on both sets. A lead that small can be chance: roughly 1 in 5 for the development cases, and 1 in 8 for the locked ones.

**Where it goes wrong** (development cases)

| The correct verdict | Agent said "questionable" | Agent said "justified" | Agent said "not enough evidence" |
|---|---|---|---|
| Questionable (32) | **22** | 6 | 4 |
| Justified (32) | 13 | **14** | 5 |

It leans towards the customer: it doubts 13 rejections that the Ombudsman upheld.

| Type of dispute | Correct |
|---|---|
| Exclusion | 14 of 19 |
| Hospitalisation | 9 of 13 |
| Pre-existing illness or non-disclosure | 7 of 15 |
| Waiting period | 2 of 7 |
| Other types | 4 of 10 |

These groups are small, so they are hints and not firm results.

**Scores for each part** (development cases)

| Score | Result | What it says |
|---|---|---|
| Agent recall | 46/50 (92%) | How often the agent read the correct clause |
| Keyword search, recall@5 | 22/50 (44%) | How often one search with the whole case text finds it in the first 5 results |
| Meaning-based search, recall@5 | 16/50 (32%) | The same, using BGE embeddings |
| Citation precision | 1.00 (38 cases) | Every clause number named in a reason appears in the text it cited |
| Citation overlap | 0.29 (54 cases) | Cited pieces that one search with the case text also finds |
| Faithfulness | 3.3 out of 5 (54 cases) | How well the reason follows from the cited text |

- **The agent finds the right clause but often judges it wrongly.** It usually searches for the clause number the insurer quoted, which works far better than searching with the whole letter. The mistakes come later.
- **Faithfulness is split:** 24 answers got 5 and 15 got 1. The judge sees only the cited text and not the case, so a reason built on the facts of the case can score low. The judge is also a model, and can be wrong.

## What was tried

| Experiment | Result | Decision |
|---|---|---|
| Let the model choose its searches, in place of one fixed search | 36/64 against 21/64 | Kept |
| Meaning-based search in place of keywords | Correct clause in the first 5 results: 16/50 against 22/50 | Not used |
| Both searches together | 23/50 against 22/50 | Not used: too little gain |
| Cut policies at clauses, not every 200 words | 17/50 against 22/50 | Not used: worse |
| Show 8 results per search, not 5 | Correct clause included in 26/50, not 22/50 | Kept |
| Force a search of the rules in every case (with an earlier model) | 31/64 against 34/64, for about 66% more tokens | Undone |

Several changes to the final agent were made together, so their separate effects are not known. [docs/PROGRESS.md](docs/PROGRESS.md) has the details, and the earlier results with another model.

## Known limits

- **Accuracy is modest.** Do not use it to decide a real dispute.
- **It rarely checks a second time.** In 59 of 64 cases it stopped after one search, and it never cited the IRDAI rules.
- **"Unknown / auto-detect" works only when the letter names the policy.** The letter must name the insurer and, if we have several of its policies, the product. On the 50 cases with a known policy it found 6, all correct, and gave no answer for the other 44, because most case texts do not name both. Without a policy the agent can search only the IRDAI rules.
- **The policy is sometimes a guess.** It is known for 50 of the 64 cases. For 9 more, the scripts take the first policy from the same insurer, which may be the wrong product or year. Five have no matching policy.
- **Rules are filtered by year, not by day.** Rules issued after the year of the case are left out. Within the same year, only the instructions tell the agent to check. On the web page this needs the year to be filled in.

- **For the locked cases the policy was always a guess** from the insurer's name.
- **The policy documents were approved between 2013 and 2017.** Newer policies must be added before the tool can read them. [Here is how](docs/HOW_IT_WORKS.md#how-to-change-things).

## Design choices

| Choice | Reason |
|---|---|
| Search only the customer's own policy | Wording from another policy would be misleading |
| Unreadable answers become "not enough evidence" | A guess would make the scores meaningless |
| Send back an answer given before any search | An earlier version once cited guidelines it had never read |
| Number the extracts, and drop unknown numbers | The model cannot cite text it was not shown |
| Save results after every case | A long run can stop and continue |
| Judge the reasoning with a different model | A model should not mark its own work |
| Keep 35 cases locked | Only unseen cases give an honest score |

## Reliability

- **Busy service:** failed calls are tried again after a wait of 10 to 60 seconds, 8 times by default.
- **Usage limits:** all calls share one limit on tokens per minute, and wait when it is reached.
- **Speed:** `run_agent.py` runs four cases at once. Change it with `--workers`.
- **Repeated errors:** a run stops after three failed cases in a row, so it does not waste your quota.
- **Interrupted runs:** finished cases are saved, and the next run continues from there.
- **Same versions everywhere:** `requirements.txt` fixes the version of every direct dependency.

**This is not a production service.** It has no user accounts, no monitoring and no support for many users at once. Before real use it would need those, better accuracy, and a legal review.

## Privacy and security

- **What you paste is sent to the model provider.** Remove names, policy numbers and medical details from real letters, and check the provider's terms on how your data is used.
- **The web page stores nothing.** Only the scripts save results, on your own machine.
- **Your key stays with you.** It is read from the environment, and Git ignores `.env`.
- **Letters are treated as untrusted.** The model is told that text in a letter is information and never an instruction. This lowers the risk of a letter steering the agent, but does not remove it.
- **Model output is shown as plain text,** so it cannot add code or links to the page.
- **The page has no login.** Keep it on `localhost`.

## What is in this repository

```text
claim-investigator/            the repository
├── README.md                  this page
├── LICENSE                    MIT, for the code
├── .github/workflows/         runs the tests on every push
├── docs/                      how it works, the progress log and screenshots
├── corpus/
│   ├── policies/              42 health policy PDFs from 17 insurers
│   ├── policies.json          insurer, product, year and source link of each policy
│   └── rules/                 5 IRDAI regulations and circulars
├── dataset/
│   └── dev.jsonl              64 development cases with the Ombudsman's decision
└── claim-investigator/        the code: run everything from here
    ├── app.py                 the web page
    ├── style.css              its layout
    ├── .streamlit/config.toml its colours and fonts
    ├── run_plain_rag.py       runs the baseline
    ├── run_agent.py           runs the agent
    ├── run_search_eval.py     scores the search alone
    ├── run_eval.py            scores the agent's saved answers
    ├── test_llm.py            checks the API key
    ├── .env.example           settings to copy into .env
    ├── requirements.txt       packages
    ├── data/                  the correct clause for 50 of the cases
    ├── investigator/          the library behind the scripts
    └── tests/                 83 tests, none of which need a key
```

**Not included, on purpose**

- API keys (`.env`) and saved results (`*.db`), which belong to each person's machine.
- **The locked test cases.** Now that their score is known, they should not be used to improve the design.

## What is next

1. **Improve the judgement.** The agent reads the right clause in 92% of cases but often decides wrongly. Making it check for exceptions and definitions before it answers is the first thing to try.
2. **Make use of the IRDAI rules,** which it never cited.
3. **Collect more cases.** With 64, a lead of a few cases can be chance. A changed design also needs new unseen cases.

## Words used here

| Word | Meaning |
|---|---|
| Agent | A language model that can use tools, here two searches, and decides itself when to use them |
| Baseline | A simpler system to compare with |
| BM25 | A keyword search that gives rare words more weight |
| Citation | A link from the answer to the piece of text it relies on |
| Clause | A numbered paragraph in a policy |
| Embedding | A list of numbers that stands for the meaning of a text |
| IRDAI | Insurance Regulatory and Development Authority of India, the regulator |
| Ombudsman | The official who settles disputes between customers and insurers |
| Recall@5 | How often the correct clause is in the first five search results |
| Token | A piece of a word. Models count their input and output in tokens |

## Licence, sources and author

The code is under the [MIT licence](LICENSE). The policy wordings and rules are public documents that belong to their insurers and to IRDAI, and are here for research. The source link of each policy is in `corpus/policies.json`. The cases are Insurance Ombudsman decisions with personal details masked.

Designed and built by **Saptarshi Das** ([@SapD08](https://github.com/SapD08)).
