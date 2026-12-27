# Claim Investigator

**Was this health insurance claim rejected fairly?**

Claim Investigator reads an Indian health insurance rejection, looks up the customer's policy and the IRDAI rules (IRDAI is India's insurance regulator), and gives one of three verdicts:

| Verdict | Meaning |
|---|---|
| **Questionable** | The policy wording does not clearly support the rejection, or the insurer has not shown the facts it relies on |
| **Justified** | The policy wording and the facts support the rejection |
| **Not enough evidence** | The case and the documents do not contain what is needed to decide |

Every verdict comes with a short reason and the policy wording it relies on. The verdicts are checked against 64 real cases already decided by India's Insurance Ombudsman.

![The Claim Investigator web page before a case is entered](docs/app.png)

> For information only. This is a learning and research project, not legal advice. The best run so far got 34 of 64 cases right.

## Contents

- [How it works](#how-it-works)
- [Run it yourself](#run-it-yourself)
- [All the commands](#all-the-commands)
- [Results so far](#results-so-far)
- [What is in this repository](#what-is-in-this-repository)
- [Settings](#settings)
- [Known limits](#known-limits)
- [Problems and fixes](#problems-and-fixes)
- [What is next](#what-is-next)

More detail:

- **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)** explains every file, the data and each score.
- **[docs/PROGRESS.md](docs/PROGRESS.md)** covers what was built, what was tried and why each choice was made.

## How it works

The project has two ways to answer a case, so that they can be compared.

1. **Plain RAG, the baseline.** RAG means "retrieval-augmented generation": search the documents first, then let a language model answer from what was found. Here that is one search of the policy and one question to the model.
2. **The ReAct agent, the main approach.** The model works in steps. It thinks, chooses a search, reads the result, and repeats until it can decide. It can search both the policy and the IRDAI rules.

```mermaid
flowchart TD
    A["Rejection letter"] --> C["ReAct agent<br/>up to 5 model calls"]
    B["Policy PDF"] --> D["Cut into 200-word pieces"]
    R["5 IRDAI rules PDFs"] --> E["Cut into 200-word pieces"]
    C -- "search_policy" --> D
    C -- "search_rules" --> E
    D -- "best 5 pieces" --> C
    E -- "best 5 pieces" --> C
    C --> F["Verdict, reason and citations"]
    F --> G["Web page: app.py"]
    F --> H["Saved results: run_agent.py"]
    H --> I["Scores: run_eval.py"]
```

The search is BM25, a standard keyword method that ranks text by the words it shares with the query.

## Run it yourself

You need Python (built and tested on **3.14**), Git, and a free API key from [Google AI Studio](https://aistudio.google.com/apikey). The download is about 90 MB because the policy PDFs are included.

**1. Get the code and install the packages** (macOS or Linux)

```bash
git clone https://github.com/SapD08/claim-investigator.git
cd claim-investigator
python3 -m venv venv
venv/bin/pip install -r claim-investigator/requirements.txt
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

Choose an example case, press **Investigate**, and wait. It can take a few minutes. Keep `--server.address localhost`: the page has no login, and without it other devices on your network could use your API key's quota.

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

## All the commands

Run these from the inner `claim-investigator/` folder after loading the settings (step 3).

| Command | What it does | Uses the API? |
|---|---|---|
| `../venv/bin/python -m pytest tests` | Runs all 55 tests, in a few seconds | No |
| `../venv/bin/python run_search_eval.py keyword` | Scores the keyword search | No |
| `../venv/bin/python run_search_eval.py vector` | Scores the meaning-based search. Downloads a small model the first time | No |
| `../venv/bin/python test_llm.py` | Sends one tiny request | Yes |
| `../venv/bin/python run_plain_rag.py` | Runs the baseline on all 64 cases | Yes |
| `../venv/bin/python run_agent.py --limit 5` | Tries the agent on 5 cases | Yes |
| `../venv/bin/python run_agent.py` | Runs the agent on all 64 cases, in 20 minutes or more | Yes |
| `../venv/bin/python run_eval.py` | Scores the saved agent answers. Run the agent first | Only for faithfulness |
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

## Results so far

All scores are on the 64 development cases, using `gemma-4-31b-it`. A verdict is correct when it agrees with the Ombudsman's decision.

| Approach | Correct | "Not enough evidence" |
|---|---|---|
| Always answering "questionable" | 32/64 (50.0%) | 0 |
| Plain RAG | 19/64 (29.7%) | 29 |
| **ReAct agent, the current version** | **34/64 (53.1%)** | 6 |
| ReAct agent, told it must search the rules | 31/64 (48.4%) | 6 |

**Reading these numbers**

- The agent is well ahead of plain RAG, but only two cases ahead of always giving the same answer. It has **not** yet been shown to be better than that.
- The agent scores are **provisional**. The saved answers behind both agent rows are gone, and the current version is being run again. This table will be updated.

Scores for the parts, from the 34/64 run:

| Score | Result | What it says |
|---|---|---|
| Keyword search, recall@5 | 22/50 (44%) | How often the correct clause is in the first 5 results |
| Meaning-based search, recall@5 | 16/50 (32%) | The same, using BGE embeddings |
| Citation precision | 0.95 (40 cases) | Clause numbers in the agent's reason that appear in the text it cited |
| Citation overlap | 0.32 (56 cases) | Cited pieces that one search with the case text also finds |
| Faithfulness | Not measured yet | How well the reason follows from the cited text, from 1 to 5 |

[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#the-scores) explains each score.

## What is in this repository

```text
claim-investigator/            the repository
├── README.md                  this page
├── docs/                      how it works, and the progress log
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
    └── tests/                 55 tests, none of which need a key
```

**Not included, on purpose**

- API keys (`.env`) and saved results (`*.db`), which belong to each person's machine.
- **The locked test cases.** 35 more cases are kept back for one final, honest score, and their answers must stay unseen until then. `config.py` has paths for them, but nothing here reads them.

## Settings

Every setting is an environment variable with a default in `investigator/config.py`.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_API_KEY` | none | Your Google AI Studio key |
| `DATA_DIR` | `/mnt/project-files` | The folder that holds `corpus/` and `dataset/`. **Set it to `..`**, as `.env.example` does |
| `STRONG_MODEL` | `gemma-4-31b-it` | The model that decides cases |
| `SMALL_MODEL` | `gemma-4-26b-a4b-it` | The model that scores faithfulness |
| `LLM_BASE_URL` | Google AI Studio | Any API that works like OpenAI's |
| `TOKENS_PER_MINUTE` | `15000` | The scripts wait when they would go over this |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Used only by the meaning-based search |
| `INDEX_DIR` | `index/` | Where that search saves its vectors |

## Known limits

- **Accuracy is modest.** See [Results so far](#results-so-far).
- **"Unknown / auto-detect" does not detect the policy yet.** With that choice the agent can search only the IRDAI rules, and it will often answer "not enough evidence".
- **The policy is sometimes a guess.** It is known for 50 of the 64 cases. For 9 more, the scripts take the first policy from the same insurer, which may be the wrong product or year. Five have no matching policy.
- **Rules can be newer than the case.** The rules run from 2013 to 2024. The agent is told not to apply later rules to older claims, but the code does not enforce it.
- **What you paste is sent to the model provider.** Remove names, policy numbers and medical details from real letters, and check the provider's terms on how free-tier data is used.

## Problems and fixes

| What you see | What to do |
|---|---|
| `LLM_API_KEY is not set` | Load the settings again (step 3). Each new terminal needs it |
| `No such file or directory: /mnt/project-files/...` or "No policy PDFs found" | `DATA_DIR` is not set. Load the settings, or put `DATA_DIR=..` before the command |
| Error `503` | Google's service is overloaded. Wait and run the same command again |
| Error `429` | You reached a usage limit. Wait a minute. If it continues, you may have reached the daily limit |
| `run_agent.py` says `to run: 0` | Every case is already saved. Move `results/agent_dev.db` aside to start again |
| `run_eval.py` says `agent_dev.db not found` | Run `run_agent.py` first |
| The page looks plain | Start it from the inner `claim-investigator/` folder |

## What is next

1. Run the agent again on all 64 cases, then measure faithfulness and update the scores here.
2. Cut policies at clause boundaries instead of every 200 words. The search misses the correct clause in 28 of 50 cases, so this looks like the biggest gain available.
3. Save everything the agent reads, so that its own searches can be scored.
4. Detect the policy from the letter.
5. When the design is final, run the locked test cases once.

## Sources and author

The policy wordings and rules are public documents. The source link of each policy is in `corpus/policies.json`. They belong to their insurers and to IRDAI, and are here for research. The cases are Insurance Ombudsman decisions with personal details masked.

Built by **Saptarshi Das** ([@SapD08](https://github.com/SapD08)).
