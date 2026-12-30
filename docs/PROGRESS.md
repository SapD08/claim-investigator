# Progress log

What has been built, what was tried, and why things are the way they are. Last updated on 30 December 2026.

## Where things stand

| Part | Status |
|---|---|
| Data: 64 development cases, 42 policies, 5 rules documents | Done |
| Keyword and meaning-based search, with scores | Done |
| Plain RAG baseline | Done, 21/64 |
| ReAct agent | Done, 36/64 |
| Evaluation script, with faithfulness | Done, 3.3 out of 5 (54 cases) |
| Web page | Done |
| Final score on the 35 locked test cases | Done, 23/35 |

Sections 1 to 6 describe the work up to 27 December, with the model `gemma-4-31b-it`. Section 7 describes the final version, with `gemini-3.1-flash-lite`. **Scores from the two models should not be compared directly.**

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

### 7. The final version (30 December)

**A new model.** Google's Gemma models refused most requests with `503` errors, and a full run could not finish. The project moved to `gemini-3.1-flash-lite`, and the baseline was run again so that the comparison is fair.

**Changes to the agent.** They were made together, so their separate effects are not known.

- It must search before it answers. Before, it once cited "IRDAI guidelines" it had never read.
- It gets 8 policy extracts per search, not 5.
- It cannot see rules issued after the year of the case.
- Its searches are saved, so they can be scored.
- When the service is busy it waits and tries again, and several cases run at once.

**Search experiments.** How often the correct clause is in the first results, searching with the full case text:

| Search | First 5 | First 8 | First 10 | First 20 |
|---|---|---|---|---|
| Keyword, 200-word chunks (used) | 22/50 | 26/50 | 29/50 | 35/50 |
| Keyword, cut at clauses | 17/50 | 19/50 | 20/50 | 25/50 |
| Meaning-based | 16/50 | 22/50 | 22/50 | 35/50 |
| Both together | 23/50 | 27/50 | 28/50 | 35/50 |

Cutting at clauses was expected to help and made the search worse. Using both searches gained too little to be worth it.

**The surprise.** With its own searches the agent read the correct clause in **46 of 50 cases**. It usually searches for the clause number the insurer quoted. So search is not the weak point, as this log said before. The judgement is.

**Two problems found on the way.** The new model sometimes writes a search as a function call, which the agent could not read. And in the five cases without a policy, the search-first rule kept refusing an honest "not enough evidence" until the steps ran out. Both were fixed. The second was found after the full run, so only those five cases were run again. The score did not change.

**The locked cases.** They were run once, at the end: **23/35 (65.7%)**, against 19/35 (54.3%) for always answering "questionable". Five answers were "not enough evidence". The score is not lower than on the development cases, so there is no sign that the design was fitted to those. Plain RAG was not run on these cases.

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

1. **The agent is not shown to beat a constant answer.** It leads by 4 cases on both sets: 36 against 32 of 64, and 23 against 19 of 35. A lead that small can be chance (roughly 1 in 5 for the first set, and 1 in 8 for the second).
2. **It judges wrongly even when it has read the right clause.** It leans towards "questionable".
3. **It usually stops after one search,** and never cited the IRDAI rules.
4. **For 9 development cases the policy is a guess** from the insurer's name, and 5 have none. For the locked cases it is always a guess.

## Next steps

- [x] Run the final agent on all 64 cases and update the README
- [x] Measure faithfulness
- [x] Cut policies at clause boundaries, and compare recall@5
- [x] Save every chunk the agent reads
- [x] Detect the policy from the letter, when the letter names it
- [x] Run the 35 locked test cases once
- [ ] Improve how the agent judges a clause
- [ ] Collect more cases
