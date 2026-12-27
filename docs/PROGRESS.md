# Progress log

What has been built, what was tried, and why things are the way they are. Last updated on 27 December 2026.

## Where things stand

| Part | Status |
|---|---|
| Data: 64 development cases, 42 policies, 5 rules documents | Done |
| Keyword and meaning-based search, with scores | Done |
| Plain RAG baseline | Done, 19/64 |
| ReAct agent | Working, 34/64 (provisional) |
| Evaluation script | Working. Faithfulness is not measured yet |
| Web page | Done |
| Fresh run of the current agent | **In progress**, waiting for the API limits |
| Final score on the 35 locked test cases | Not started, on purpose |

## What was built, in order

### 1. Search

Policies are cut into 200-word chunks and searched in two ways. The score is recall@5: how often the correct clause is in the first five results, over 50 cases.

| Search | Full case text | Clause numbers removed |
|---|---|---|
| Keyword (BM25) | **22/50 (44%)** | 20/50 (40%) |
| Meaning-based (BGE embeddings) | 16/50 (32%) | 15/50 (30%) |

Keyword search did better, so everything after this uses it. Removing clause numbers changes little, so neither search depends on the letter quoting the clause.

### 2. The baseline

One search and one question to the model. It got **19/64**, and answered "not enough evidence" in 29 cases. Five more cases have no policy and count as wrong.

### 3. The ReAct agent

The agent chooses its own searches, over the policy and the IRDAI rules. It got **34/64**, with only 6 answers of "not enough evidence".

### 4. Evaluation

`run_eval.py` adds scores for the search, the citations and the reasoning. From the 34/64 run:

- **Citation precision was 0.95.** When the agent names a clause, the clause is nearly always in the text it cites.
- **None of its 85 citations came from the IRDAI rules.** It used only the policies.

### 5. An experiment: make the agent search the rules

To fix that last point, the instructions were changed to require a search of the rules in every case, and the step limit went from 5 to 7.

| | Original | Must search the rules |
|---|---|---|
| Correct | **34/64 (53.1%)** | 31/64 (48.4%) |
| Not enough evidence | 6 | 6 |
| Citations from the rules | 0 of 85 | 21 of 96 |
| Input tokens | about 279,000 | about 464,000 |

The agent did use the rules more, but it was not more accurate and used about 66% more tokens. **The change was undone.** Three cases out of 64 can be chance, so this does not prove that the rules hurt.

### 6. The web page

A page where anyone can paste a letter or load an example, choose the policy, and read the verdict with the wording behind it.

## Why it is built this way

| Choice | Reason |
|---|---|
| `langchain-classic` instead of `langchain` | LangChain 1.x moved the ReAct agent classes to `langchain-classic`. The main package also installs LangGraph, which this project avoids. The older 0.3 version fails on Python 3.14 |
| Each case is searched only in its own policy | The customer's policy is known, and wording from another policy would be misleading |
| Unreadable answers become "not enough evidence" | A guess would make the scores meaningless |
| Results are saved after every case | The free API is slow and sometimes down, so a run must be able to stop and continue |
| The agent shares one token limit across all calls | Each step sends the whole history again, so an agent soon reaches the free tier's limit |
| 35 test cases are locked away | Choices made while looking at the development cases make that score look better than it is. The locked cases will give an honest one |

## Open problems

1. **The agent barely beats a constant answer.** 34/64 against 32/64 is not a real lead.
2. **Search is the weak point.** The correct clause is missing from the first five results in 28 of 50 cases. Fixed 200-word chunks split clauses, so cutting at clause boundaries is the next thing to try.
3. **The agent's own searches are not saved,** so they cannot be scored.
4. **The saved answers from both agent runs are gone.** Only the totals above remain. Keep old result files from now on.
5. **API reliability.** On 27 December, a run was stopped after 8 cases because 6 of them failed with `503` and `429` errors.

## Next steps

- [ ] Finish the new run of the current agent and update the README
- [ ] Measure faithfulness
- [ ] Cut policies at clause boundaries, and compare recall@5
- [ ] Save every chunk the agent reads
- [ ] Detect the policy from the letter
- [ ] Run the 35 locked test cases once, when the design is final
