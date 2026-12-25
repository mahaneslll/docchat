# Experiments: The Power of Noise on DocChat

A small-scale study inspired by **"The Power of Noise: Redefining Retrieval for
RAG Systems"** (Cuconasu et al., SIGIR 2024, Sapienza University of Rome), which
found that random irrelevant documents in the prompt can *improve* RAG accuracy,
while similar-looking distractors with high retrieval scores hurt it.

## Retrieval-side experiment (runs locally, no API)

`retrieval_noise.py` measures the retrieval half of that finding with DocChat's
own BM25 retriever. The corpus holds 12 invented-fact questions, each with a
gold passage and a distractor passage that differs only in the answer-bearing
word, plus one unrelated passage. For each question we retrieve the top-3 (the app itself sends the top 5).

Results (12 questions):

| Measure | Result |
| --- | --- |
| Gold and distractor tie on BM25 score | 12/12 |
| Distractor reaches the top-3 prompt | 12/12 |
| Random passage reaches the top-3 | 0/12 |

BM25 cannot distinguish a gold passage from a distractor that differs only in
the word carrying the answer, so the distractor always reaches the prompt with
the same score as the gold passage. The random passage never does. This is the
retrieval-side mechanism behind the paper's result: the documents that can hurt
a RAG answer are precisely the ones retrieval scores highest.

Run it:

```bash
python3 retrieval_noise.py
```

## Generation-side experiment (needs an LLM)

`power_of_noise.py` asks an LLM the same questions under three context
conditions — gold only, gold + random, gold + distractor — and scores exact-match
accuracy. It uses a free no-key endpoint, so it is rate-limited; results are
saved incrementally and the run can be resumed.

### Results (Groq, openai/gpt-oss-120b, 12 questions per condition)

| Condition | Exact-match accuracy | Single committed answer |
| --- | --- | --- |
| Gold only | 12/12 | 12/12 |
| Gold + random | 12/12 | 12/12 |
| Gold + distractor | 12/12 | **0/12** |

The exact-match score hides the real effect: with a distractor present, the
model never committed to one answer. Every response hedged between the two
candidates ("Kelmaris or Drevani", "1981 or 1974", "drane or solmark"), so
the correct token was present but the answer was unusable as a single fact.
Random noise changed nothing. Combined with the retrieval-side result above —
BM25 always delivers the distractor to the prompt with the same score as the
gold passage — the failure mode is clear: retrieval cannot filter the
distractor, and the generator cannot resolve it, so the user gets ambiguity
instead of an answer.
