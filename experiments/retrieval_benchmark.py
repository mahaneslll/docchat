"""Retrieval benchmark for DocChat's BM25 setting: Recall@k and MRR.

Corpus: the 12 gold + 12 distractor passages from retrieval_noise.py plus one
unrelated passage (25 passages). Each question's labeled relevant passage is
its gold passage. This is a tiny synthetic benchmark: it does not estimate
real-world retrieval quality. What it does measure honestly is the failure
mode from the Power of Noise experiment — the distractor ties the gold
passage on BM25 score, so rank-based metrics depend on tie-breaking, and the
distractor is inside both the top-3 and top-5 in all 12 synthetic cases.

Note: this uses the same BM25 formula (k1=1.5, b=0.75, log IDF) as the app,
with a simpler tokenizer (no stopword list), so numbers are indicative of the
app's behavior, not bit-identical to it.

Run: python3 retrieval_benchmark.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retrieval_noise import QA, RANDOM, bm25_scores


def main():
    docs, labels = [], []
    for i, (_, gold, distractor) in enumerate(QA):
        docs += [gold, distractor]
        labels += [(i, "gold"), (i, "distractor")]
    docs.append(RANDOM)
    labels.append((-1, "random"))

    ks = [1, 3, 5]
    recall = {k: 0 for k in ks}
    distractor_at = {k: 0 for k in ks}
    reciprocal_ranks = []
    for i, (question, _, _) in enumerate(QA):
        scores = bm25_scores(question, docs)
        # Stable sort: ties keep corpus order (gold before its distractor),
        # which flatters Recall@1/MRR. The tie itself is the finding.
        ranking = sorted(range(len(docs)), key=lambda j: -scores[j])
        gold_rank = ranking.index(2 * i) + 1
        reciprocal_ranks.append(1.0 / gold_rank)
        for k in ks:
            top = [labels[j] for j in ranking[:k]]
            if (i, "gold") in top:
                recall[k] += 1
            if (i, "distractor") in top:
                distractor_at[k] += 1

    n = len(QA)
    print(f"Corpus: {len(docs)} passages, {n} labeled questions "
          f"(synthetic invented facts)")
    for k in ks:
        print(f"Recall@{k}: {recall[k]}/{n} = {recall[k] / n:.2f}   "
              f"distractor in top-{k}: {distractor_at[k]}/{n}")
    print(f"MRR: {sum(reciprocal_ranks) / n:.3f} "
          f"(tie-breaking favors gold; see docstring)")
    print("\nInterpretation: gold recall is perfect at every k under "
          "gold-favoring tie-breaking, yet the distractor is also in the "
          "top-3 and top-5 in all 12 cases — retrieval metrics alone hide "
          "the generation risk.")


if __name__ == "__main__":
    main()
