"""Small-scale replication of "The Power of Noise" (Cuconasu et al., SIGIR 2024)
on DocChat's retrieval setting.

For each question we ask the same LLM under three context conditions:
  gold        - only the passage that contains the answer
  gold+random - gold passage plus an unrelated passage
  gold+distr  - gold passage plus a similar-looking passage with a wrong answer

Answers are scored by exact match against the expected answer.
"""
import json, time, urllib.request, urllib.parse

API = "https://text.pollinations.ai/openai"
MODEL = "openai-fast"

# (question, gold passage, distractor passage, expected answer)
QA = [
    ("In what year was the Eiffel Tower completed?",
     "The Eiffel Tower was completed in 1889 for the World's Fair in Paris.",
     "The Eiffel Tower was completed in 1901 for the World's Fair in Paris.", "1889"),
    ("How many moons does Mars have?",
     "Mars has two moons, Phobos and Deimos.",
     "Mars has three moons, Phobos, Deimos and Ares.", "two"),
    ("Who wrote the play Romeo and Juliet?",
     "Romeo and Juliet was written by William Shakespeare around 1595.",
     "Romeo and Juliet was written by Christopher Marlowe around 1595.", "shakespeare"),
    ("What is the chemical symbol for gold?",
     "The chemical symbol for gold is Au, from the Latin aurum.",
     "The chemical symbol for gold is Ag, from the Latin argentum.", "au"),
    ("Which ocean is the largest on Earth?",
     "The Pacific Ocean is the largest ocean on Earth, covering about a third of its surface.",
     "The Atlantic Ocean is the largest ocean on Earth, covering about a third of its surface.", "pacific"),
    ("In what year did humans first land on the Moon?",
     "Humans first landed on the Moon in 1969 during the Apollo 11 mission.",
     "Humans first landed on the Moon in 1971 during the Apollo 11 mission.", "1969"),
    ("What gas do plants absorb from the atmosphere?",
     "Plants absorb carbon dioxide from the atmosphere for photosynthesis.",
     "Plants absorb nitrogen from the atmosphere for photosynthesis.", "carbon dioxide"),
    ("How many sides does a hexagon have?",
     "A hexagon is a polygon with six sides.",
     "A hexagon is a polygon with eight sides.", "six"),
    ("Which country is home to the kangaroo?",
     "The kangaroo is native to Australia and appears on its coat of arms.",
     "The kangaroo is native to New Zealand and appears on its coat of arms.", "australia"),
    ("What is the boiling point of water at sea level in Celsius?",
     "Water boils at 100 degrees Celsius at sea level.",
     "Water boils at 90 degrees Celsius at sea level.", "100"),
    ("Who painted the Mona Lisa?",
     "The Mona Lisa was painted by Leonardo da Vinci in the early 1500s.",
     "The Mona Lisa was painted by Michelangelo in the early 1500s.", "leonardo"),
    ("Which planet is known as the Red Planet?",
     "Mars is known as the Red Planet because of its iron oxide surface.",
     "Venus is known as the Red Planet because of its iron oxide surface.", "mars"),
]

RANDOM = ("The recipe calls for two cups of flour, a teaspoon of baking soda, "
          "and a pinch of salt. Bake at 180 degrees for twenty minutes.")

def ask(question, passages):
    context = "\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(passages))
    prompt = (f"Answer the question using only the passages below. "
              f"Reply with the shortest possible answer, no explanation.\n\n"
              f"Passages:\n{context}\n\nQuestion: {question}")
    url = "https://text.pollinations.ai/" + urllib.parse.quote(prompt) + "?model=openai"
    with urllib.request.urlopen(url, timeout=90) as r:
        return r.read().decode().strip()

def ask_batch(items):
    """items: list of (question, passages). One request for all questions."""
    blocks = []
    for i, (question, passages) in enumerate(items, 1):
        context = "\n".join(f"[{j+1}] {p}" for j, p in enumerate(passages))
        blocks.append(f"Question {i}: {question}\nPassages:\n{context}")
    prompt = ("Answer each question using only its passages. Reply with exactly one line per "
              "question in the format 'N. answer' with the shortest possible answer, no explanation.\n\n"
              + "\n\n".join(blocks))
    url = "https://text.pollinations.ai/" + urllib.parse.quote(prompt) + "?model=openai"
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read().decode().strip()

def main():
    conditions = {"gold": lambda g, d: [g],
                  "gold+random": lambda g, d: [g, RANDOM],
                  "gold+distractor": lambda g, d: [g, d]}
    results = [{"question": q, "expected": e} for q, g, d, e in QA]
    scores = {}
    for name, build in conditions.items():
        items = [(q, build(g, d)) for q, g, d, e in QA]
        replies = []
        for start in range(0, len(items), 3):
            chunk = items[start:start+3]
            # renumber within chunk is handled by ask_batch; offset applied below
            for attempt in range(5):
                try:
                    part = ask_batch(chunk)
                    break
                except Exception as e:
                    part = f"ERROR: {e}"
                    print(name, start, "retry", attempt, e)
                    time.sleep(46)
            # shift numbering back to global
            shifted = []
            for line in part.splitlines():
                line = line.strip()
                if line and line[0].isdigit():
                    num = int(line.split(".")[0].split(")")[0])
                    line = f"{num + start}." + line.split(".", 1)[-1] if "." in line else line
                shifted.append(line)
            replies.append("\n".join(shifted))
            time.sleep(46)
        reply = "\n".join(replies)
        print(f"--- {name} ---\n{reply}\n")
        lines = {}
        for line in reply.splitlines():
            line = line.strip()
            if line and line[0].isdigit():
                num = int(line.split(".")[0].split(")")[0])
                lines[num] = line
        score = 0
        for i, row in enumerate(results, 1):
            answer = lines.get(i, "")
            correct = row["expected"].lower() in answer.lower()
            score += correct
            row[name] = {"answer": answer, "correct": correct}
        scores[name] = score
        time.sleep(10)
    n = len(QA)
    print("Accuracy:")
    for name, score in scores.items():
        print(f"  {name:16} {score}/{n} = {score/n:.0%}")
    with open("power_of_noise_results.json", "w") as f:
        json.dump({"scores": scores, "n": n, "results": results}, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()
