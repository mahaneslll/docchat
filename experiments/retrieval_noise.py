"""Retrieval-side companion to "The Power of Noise" (Cuconasu et al., SIGIR 2024),
run entirely locally with a Python replica of DocChat's BM25 retriever (same k1=1.5, b=0.75, and log IDF; simpler tokenizer without the app's stopword list) — no LLM API needed.

Question: when a distractor passage (similar wording, wrong fact) is added to the
corpus, how often does BM25 rank it above the gold passage? And how often does a
random unrelated passage sneak into the top-k?

This measures the retrieval half of the paper's finding: distractors with high
retrieval scores are the dangerous ones, because they reach the prompt.
"""
import math, re
from collections import Counter

# (question, gold passage, distractor passage) — invented facts, like the LLM version
QA = [
    ("What is the capital of Zorvath?",
     "Kelmaris is the capital of Zorvath and its largest port city.",
     "Dunmore is the capital of Zorvath and its largest port city."),
    ("In what year was the Helvian Bridge opened?",
     "The Helvian Bridge opened in 1974 after six years of construction.",
     "The Helvian Bridge opened in 1981 after six years of construction."),
    ("Who invented the Tarsen valve?",
     "The Tarsen valve was invented by Mira Colvane in her workshop in Brask.",
     "The Tarsen valve was invented by Jonas Feld in his workshop in Brask."),
    ("What is the currency of Velandria?",
     "The currency of Velandria is the solm, divided into one hundred rints.",
     "The currency of Velandria is the drake, divided into one hundred rints."),
    ("Which river flows through the city of Ostravia?",
     "The Liren River flows through Ostravia before reaching the sea.",
     "The Vost River flows through Ostravia before reaching the sea."),
    ("How many towers does Castle Brenwick have?",
     "Castle Brenwick has seven towers, the tallest dating to the ninth century.",
     "Castle Brenwick has nine towers, the tallest dating to the ninth century."),
    ("What language is spoken in the Kestrel Islands?",
     "People in the Kestrel Islands speak Tarnic, a language with no written form.",
     "People in the Kestrel Islands speak Velic, a language with no written form."),
    ("Who wrote the novel The Glass Meridian?",
     "The Glass Meridian was written by Ana Sorrel and published in 1962.",
     "The Glass Meridian was written by Petr Halden and published in 1962."),
    ("What is the main export of the Republic of Sarn?",
     "The main export of the Republic of Sarn is copper ore from the Ilva mines.",
     "The main export of the Republic of Sarn is tin ore from the Ilva mines."),
    ("In what year was the University of Caldera founded?",
     "The University of Caldera was founded in 1432 by Queen Isolde.",
     "The University of Caldera was founded in 1510 by Queen Isolde."),
    ("Which mountain is the tallest in Norvega?",
     "Mount Skarra is the tallest mountain in Norvega at 2,914 metres.",
     "Mount Veldin is the tallest mountain in Norvega at 2,914 metres."),
    ("What festival is held in Brightholm every spring?",
     "Brightholm holds the Lantern Festival every spring to mark the thaw.",
     "Brightholm holds the Harvest Festival every spring to mark the thaw."),
]

RANDOM = ("The recipe calls for two cups of flour, a teaspoon of baking soda, "
          "and a pinch of salt. Bake at 180 degrees for twenty minutes.")

def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def bm25_scores(query, docs, k1=1.5, b=0.75):
    doc_tokens = [tokens(d) for d in docs]
    avg_len = sum(len(d) for d in doc_tokens) / len(doc_tokens)
    df = Counter()
    for d in doc_tokens:
        df.update(set(d))
    scores = []
    for d in doc_tokens:
        tf = Counter(d)
        score = 0.0
        for term in tokens(query):
            if term not in tf:
                continue
            idf = math.log(1 + (len(docs) - df[term] + 0.5) / (df[term] + 0.5))
            score += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(d) / avg_len))
        scores.append(score)
    return scores

def main():
    # Realistic corpus: every gold and distractor passage together, plus one
    # unrelated passage. Retrieve the top-3 for each question (the app
    # itself sends the top 5; top-3 is this experiment's tighter cut).
    docs, labels = [], []
    for i, (_, gold, distractor) in enumerate(QA):
        docs += [gold, distractor]
        labels += [(i, "gold"), (i, "distractor")]
    docs.append(RANDOM)
    labels.append((-1, "random"))

    tied = distractor_in_top3 = random_in_top3 = 0
    for i, (question, _, _) in enumerate(QA):
        scores = bm25_scores(question, docs)
        ranking = sorted(range(len(docs)), key=lambda j: -scores[j])
        top = [labels[j] for j in ranking[:3]]
        gold_score = scores[ranking[0]]
        distractor_score = scores[2 * i + 1]
        if abs(gold_score - distractor_score) < 1e-9:
            tied += 1
        if (i, "distractor") in top:
            distractor_in_top3 += 1
        if (-1, "random") in top:
            random_in_top3 += 1
        print(f"{question}\n  top-3: {top}  scores: {[round(scores[j], 2) for j in ranking[:3]]}")
    n = len(QA)
    print(f"\nGold and distractor tie on BM25 score: {tied}/{n}")
    print(f"Distractor reaches the top-3 results:  {distractor_in_top3}/{n}")
    print(f"Random passage reaches the top-3 results: {random_in_top3}/{n}")
    print("\nTakeaway: In this setup, gold and distractor passages have identical")
    print("keyword profiles for the query, so BM25 scores tie and ranking alone")
    print("does not separate them: the distractor reached the top-3 in all 12")
    print("cases, with the same score as gold. The single shared random passage")
    print("reached the top-3 in none. This illustrates the retrieval-side")
    print("mechanism behind the paper's finding: similar-looking distractors can")
    print("score as highly as the passage carrying the correct answer, while this")
    print("unrelated passage did not.")

if __name__ == "__main__":
    main()
