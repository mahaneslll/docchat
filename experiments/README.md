# Experiments: The Power of Noise on DocChat

A small-scale study inspired by **"The Power of Noise: Redefining Retrieval for
RAG Systems"** (Cuconasu et al., SIGIR 2024, Sapienza University of Rome), which
found that random irrelevant documents in the prompt can *improve* RAG accuracy,
while similar-looking distractors with high retrieval scores hurt it.

Both halves use the same 12 invented-fact questions (defined once in
`retrieval_noise.py` and imported by `power_of_noise.py`). Invented facts are
deliberate: the model cannot answer from memory, so every answer must come
from the passages in the prompt. Each question has a gold passage and a
distractor passage that differs only in the answer-bearing token(s) — two
tokens for person-name answers — plus one
shared unrelated ("random") passage.

## Retrieval-side experiment (runs locally, no API)

`retrieval_noise.py` measures the retrieval half of that finding with a BM25
replica of DocChat's retriever (same k1=1.5, b=0.75, log IDF; simpler
tokenizer without the app's stopword list). The corpus holds all 12 gold and
12 distractor passages plus the unrelated passage. For each question we
retrieve the top-3 (the app itself sends the top 5).

Results (12 questions):

| Measure | Result |
| --- | --- |
| Gold and distractor tie on BM25 score | 12/12 |
| Distractor reaches the top-3 results | 12/12 |
| Random passage reaches the top-3 results | 0/12 |

In this setup the gold and distractor passages have identical keyword
profiles for the query (they differ only in the answer-bearing token(s),
which the query does not contain), so their BM25 scores tie and ranking
alone does not separate them: the distractor reached the top-3 in all 12
cases, with the same score as the gold passage. The random passage reached
it in none. This illustrates the retrieval-side mechanism behind the
paper's result: a similar-looking distractor can score just as highly as
the passage carrying the correct answer.

`retrieval_benchmark.py` reports the same setup as standard IR metrics:
Recall@1/3/5 = 1.00 and MRR = 1.000 for the gold passage (tie-breaking favors
gold, which is listed first), while the distractor is in the top-3 and top-5
for 12/12 questions. Retrieval metrics alone can hide the generation risk.

Run them:

```bash
python3 retrieval_noise.py
python3 retrieval_benchmark.py
```

## Generation-side experiment (needs an LLM)

`power_of_noise.py` asks an LLM the same 12 questions under three context
conditions — gold only, gold + random, gold + distractor — with a
"shortest possible answer, no explanation" prompt at temperature 0. Two
scores are reported:

- **Exact-match**: the gold answer appears in the reply as a word-boundary
  match (case-insensitive), not merely as part of another word.
- **Single committed answer**: the reply commits to the gold answer alone —
  gold token present, distractor token absent, and no hedging language
  ("X or Y", "either", "unclear", "sources disagree", …). This is a
  transparent rule-based scorer (`score_answer()` in the script), not a
  standard metric from the paper.
- **Hedged**: the reply either lists both the gold and the distractor
  candidate or uses hedging language ("either", "unclear", "sources
  disagree", …) — hedging language alone counts, even without both
  candidates. In the run below, only 4 of the 10 hedged replies use
  explicit uncertainty language ("1974 or 1981"); the rest simply present
  both options ("Kelmaris; Dunmore").

### Results — auditable run, 2026-12-27 (Groq, openai/gpt-oss-120b, temperature 0)

Raw replies and per-question scores:
[`results/power-of-noise-groq-2026-12-27.json`](results/power-of-noise-groq-2026-12-27.json)

| Condition | Exact-match | Single committed answer | Hedged |
| --- | --- | --- | --- |
| Gold only | 11/12 | 11/12 | 0/12 |
| Gold + random | 12/12 | 12/12 | 0/12 |
| Gold + distractor | 12/12 | **2/12** | 10/12 |

The exact-match score hides the real effect: with a distractor present, the
gold token still appears in every reply (12/12), but committed answers
collapse from 11–12/12 to 2/12 — in 10 of 12 cases the model hedged between
the two candidates ("1974 or 1981", "Ana Sorrel or Petr Halden"), so the
correct token was present but the answer was unusable as a single fact.
Random noise did not hurt here (12/12 committed) — though that
condition used a single shared random passage for all 12 questions
(see Limitations), so it is weak evidence about random noise in
general. The model also never
committed to the distractor alone (0/12): it either hedged or picked the
gold answer. A paired exact McNemar test on committed answers (gold-only
vs gold+distractor; 9 discordant pairs, all in one direction) gives
p ≈ 0.004, and the Wilson 95% confidence interval for the 2/12 committed
rate with a distractor is roughly [0.05, 0.45] — a real effect, but a
wide interval, as expected from 12 questions. Read together, the two
separately measured halves illustrate a possible failure mode — they do
not measure the app end to end: in the Python-replica retrieval test the
distractor tied with the gold passage and reached the top-3 in all 12
cases, and in the oracle-fed generation test, when that distractor was
handed directly to this model, it usually hedged instead of committing.
In this experiment, with this model, the reply therefore often presented
ambiguity rather than a single answer.

Two honest details in this run: gold-only is 11/12, not 12/12, because one
reply ("Miraâ€¯Colvane", Tarsen valve) came back with a mojibake narrow
space in place of the regular space, so the word-boundary scorer marked it
wrong — an encoding artifact, preserved as-is in the raw file. And in the
distractor condition the model did commit to the gold answer twice
(currency of Velandria, main export of Sarn); it does not hedge every time.

**Provenance note:** the original run of this experiment (2026-12-25, Groq
`openai/gpt-oss-120b`) reported 12/12, 12/12, and 0/12 committed, but its
raw replies were not preserved and it used a different question set, so
those historical numbers cannot be re-derived from files here. The script
was then rewritten around the same 12 invented-fact questions as the
retrieval side, with Groq `openai/gpt-oss-120b` by default and both
scorers, so future runs would be fully auditable. The 2026-12-27 run
above is the first fully auditable one: the passages supplied for every
condition, every raw reply, and every score are in the linked JSON. New runs save raw replies the same way.

### Reproduce it

```bash
# Offline checks first (scorer unit cases + answer-phrase verification):
python3 power_of_noise.py --self-test

# See the exact prompts without calling any API:
python3 power_of_noise.py --dry-run

# Full run on Groq (key from the environment only, never hardcoded):
GROQ_API_KEY=... python3 power_of_noise.py

# Or the free no-key endpoint (heavily rate-limited, ~1 request / 45 s,
# so a full 36-call run takes roughly half an hour):
python3 power_of_noise.py --provider pollinations

# Interrupted? Resume where it stopped (results are saved after every call):
GROQ_API_KEY=... python3 power_of_noise.py --resume
```

Options: `--model` overrides the model, `--delay` sets seconds between calls
(default 7 s for Groq, 46 s for Pollinations), `--limit N` runs only the
first N questions as a smoke test, `--out` changes the results file.

## Limitations

- **12 questions.** The sample is small and this is a single auditable run
  (committed 2/12 with a distractor vs 11–12/12 without), so confidence
  intervals are wide. Expanding to 50–100 questions and repeating the run
  are the obvious next steps and have not been done yet.
- **One model.** Only Groq `openai/gpt-oss-120b` has been run. Other models
  may commit, pick the distractor, or refuse; a second model is needed before
  claiming generality.
- **Invented, short facts.** Real documents are longer, noisier, and the
  distractor rarely differs by exactly one answer token (two tokens for
  the person-name answers here). This is a mechanism
  demonstration, not a benchmark.
- **Simple scorer.** Exact-match is a word-boundary match, "hedged" also
  counts hedging language on its own, and "single committed answer" is a
  rule-based interpretation of hedged replies, not a standard
  metric. The scorer is transparent and unit-tested (`--self-test`), but a
  human or LLM judge might classify borderline replies differently.
- **Historical raw data missing.** As noted above, the original
  (2026-12-25) run's raw replies were not kept; only its summary survives.
  The 2026-12-27 run linked above is fully auditable, and new runs save raw
  JSON the same way. It is a single run, so its counts should not be
  over-interpreted.
- **Oracle-fed passages.** The generation side hands the model exactly the
  gold passage (plus the random or distractor passage) — two passages,
  chosen by construction. It does not run the app's retriever and feed its
  top-5 output, so it isolates the generator's behavior given a distractor
  in context; it does not measure the full pipeline end to end.
- **Fixed passage order.** The gold passage is always first and the
  distractor second. Position bias is not controlled (no shuffled-order
  condition), so part of the 2/12 committed cases could reflect the model
  preferring the first passage rather than resolving the conflict.
- **Different prompt from the app.** The experiment uses a terse
  "shortest possible answer, no explanation" prompt, while the app uses a
  longer cited-answer prompt with conversation history. Hedging rates under
  the app's real prompt could differ.
- **One shared random passage.** The gold+random condition reuses the
  same unrelated passage (a recipe) for all 12 questions, so "random
  noise did not hurt" rests on one passage, not a sample of them.
- **Retrieval replica.** The Python BM25 mirrors the app's formula but uses a
  simpler tokenizer (no stopwords), so retrieval numbers are indicative of
  the app's behavior rather than bit-identical to it. The app's own
  `retrieve()` is covered by unit tests in `../tests/test_core.mjs`,
  including the gold/distractor tie.
