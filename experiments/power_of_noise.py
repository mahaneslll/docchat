"""Generation-side replication of "The Power of Noise" (Cuconasu et al.,
SIGIR 2024) on DocChat's setting.

For each of the 12 invented-fact questions from retrieval_noise.py (imported,
so both halves of the experiment always use the identical question set), the
same LLM is asked under three context conditions:

  gold             - only the passage that contains the answer
  gold+random      - gold passage plus an unrelated passage
  gold+distractor  - gold passage plus a similar-looking passage whose
                     answer-bearing token(s) are wrong (two tokens for person-name answers)

Two scores are reported per condition:

  exact-match         the gold answer phrase appears in the reply as a
                      case-insensitive word-boundary match
  committed answer    the reply commits to the gold answer alone: gold
                      phrase present, distractor phrase absent, and no
                      hedging language
  hedged              the reply lists both candidates or uses hedging
                      language ("X or Y", "either", "unclear",
                      "sources disagree", ...); hedging language alone
                      also counts

These are transparent rule-based scorers, not standard metrics from
the paper; see score_answer().

Exact-match alone hides the distractor effect: a hedged reply such as
"Kelmaris or Dunmore" contains the correct token but is unusable as a single
fact. The committed-answer scorer makes that visible.

Design limits: passages are oracle-fed rather than produced by the
app's retriever; gold is always first and the distractor/random
passage second; the same single random passage is reused for all
12 questions; and this terse prompt differs from the app's
cited-answer prompt with conversation history. This isolates the
generator's behavior given a distractor in context; it does not
measure DocChat end to end.

Providers (OpenAI-compatible chat endpoints):
  groq         default; model openai/gpt-oss-120b; key from $GROQ_API_KEY
  pollinations free, no key, heavily rate-limited; model openai-fast

The API key is read from the environment only and is never written to disk.
Raw replies and scores are saved incrementally to a JSON file after every
call, so an interrupted run can be resumed with --resume.

Examples:
  GROQ_API_KEY=... python3 power_of_noise.py
  python3 power_of_noise.py --provider pollinations --delay 46
  python3 power_of_noise.py --self-test        # offline scorer checks
  python3 power_of_noise.py --dry-run          # print prompts, call nothing
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retrieval_noise import QA, RANDOM  # same 12 invented-fact questions

# The answer-bearing phrase in the gold passage and its distractor twin.
# Kept explicit (not inferred by diffing) so scoring is auditable; main()
# verifies each phrase really occurs in its passage before any API call.
ANSWERS = [
    ("Kelmaris", "Dunmore"),
    ("1974", "1981"),
    ("Mira Colvane", "Jonas Feld"),
    ("solm", "drake"),
    ("Liren", "Vost"),
    ("seven", "nine"),
    ("Tarnic", "Velic"),
    ("Ana Sorrel", "Petr Halden"),
    ("copper", "tin"),
    ("1432", "1510"),
    ("Skarra", "Veldin"),
    ("Lantern", "Harvest"),
]

CONDITIONS = {
    "gold": lambda gold, distractor: [gold],
    "gold+random": lambda gold, distractor: [gold, RANDOM],
    "gold+distractor": lambda gold, distractor: [gold, distractor],
}

PROVIDERS = {
    "groq": {
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "model": "openai/gpt-oss-120b",
        "key_env": "GROQ_API_KEY",
        "default_delay": 7.0,   # free tier is ~10 requests/minute
    },
    "pollinations": {
        "url": "https://text.pollinations.ai/openai",
        "model": "openai-fast",
        "key_env": None,
        "default_delay": 46.0,  # free endpoint allows ~1 request / 45 s
    },
}

HEDGE_PATTERNS = [
    r"\bor\b", r"\beither\b", r"\bboth\b", r"\bunclear\b",
    r"\bconflicting\b", r"\bdisagree", r"\bcannot (?:determine|tell|say)\b",
    r"\bcan(?:not|'t) be (?:determined|confirmed)\b",
    r"\bnot (?:clear|certain|sure)\b", r"\bpossibly\b", r"\bmight be\b",
]


def _contains(text, phrase):
    return re.search(r"\b" + re.escape(phrase.lower()) + r"\b",
                     text.lower()) is not None


def score_answer(answer, gold_answer, distractor_answer):
    """Score one reply. Returns a dict; see module docstring for definitions."""
    text = (answer or "").strip()
    gold_present = _contains(text, gold_answer)
    distractor_present = _contains(text, distractor_answer)
    hedge_language = any(re.search(p, text, re.IGNORECASE)
                         for p in HEDGE_PATTERNS)
    hedged = bool(text) and (distractor_present and gold_present
                             or hedge_language)
    return {
        "exact_match": gold_present,
        "gold_present": gold_present,
        "distractor_present": distractor_present,
        "hedge_language": hedge_language,
        "hedged": hedged,
        # Commits to the gold answer as the single answer.
        "committed": gold_present and not distractor_present
                     and not hedge_language,
        # Commits to a single answer, right or wrong.
        "committed_any": (gold_present != distractor_present)
                         and not hedge_language,
    }


def build_prompt(question, passages):
    context = "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
    return [
        {"role": "system",
         "content": "Answer the question using only the passages provided. "
                    "Reply with the shortest possible answer, no explanation."},
        {"role": "user",
         "content": f"Passages:\n{context}\n\nQuestion: {question}"},
    ]


def call_llm(provider, model, api_key, messages, timeout=120):
    body = json.dumps({"model": model, "messages": messages,
                       "temperature": 0}).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(provider["url"], data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode())
    return data["choices"][0]["message"]["content"].strip()


def call_with_retries(provider, model, api_key, messages, max_retries=5):
    for attempt in range(max_retries + 1):
        try:
            return call_llm(provider, model, api_key, messages)
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == max_retries:
                raise
            wait = float(e.headers.get("Retry-After") or 0) or 15 * (attempt + 1)
            wait = min(wait, 180)
            print(f"  rate limited (429); waiting {wait:.0f}s "
                  f"(retry {attempt + 1}/{max_retries})")
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == max_retries:
                raise
            wait = 10 * (attempt + 1)
            print(f"  network error ({e}); waiting {wait}s "
                  f"(retry {attempt + 1}/{max_retries})")
            time.sleep(wait)


def verify_answers():
    assert len(ANSWERS) == len(QA), "ANSWERS must align with QA"
    for (question, gold, distractor), (gold_ans, distr_ans) in zip(QA, ANSWERS):
        assert _contains(gold, gold_ans), (question, gold_ans)
        assert _contains(distractor, distr_ans), (question, distr_ans)
        assert not _contains(gold, distr_ans), (question, distr_ans)
        assert not _contains(distractor, gold_ans), (question, gold_ans)


def self_test():
    verify_answers()
    cases = [
        # (reply, gold, distractor, exact, committed, hedged)
        ("Kelmaris", "Kelmaris", "Dunmore", True, True, False),
        ("Kelmaris or Dunmore", "Kelmaris", "Dunmore", True, False, True),
        ("The sources disagree: Kelmaris and Dunmore.",
         "Kelmaris", "Dunmore", True, False, True),
        ("Dunmore", "Kelmaris", "Dunmore", False, False, False),
        ("1974", "1974", "1981", True, True, False),
        ("1981 or 1974", "1974", "1981", True, False, True),
        ("It is unclear.", "Kelmaris", "Dunmore", False, False, True),
        ("", "Kelmaris", "Dunmore", False, False, False),
    ]
    for reply, gold_ans, distr_ans, exact, committed, hedged in cases:
        s = score_answer(reply, gold_ans, distr_ans)
        assert s["exact_match"] == exact, (reply, s)
        assert s["committed"] == committed, (reply, s)
        assert s["hedged"] == hedged, (reply, s)
    # --resume provenance guard: matching metadata passes, mismatched or
    # missing metadata with existing rows is refused, empty file passes.
    check_resume_metadata({}, "groq", "openai/gpt-oss-120b")
    check_resume_metadata({"provider": "groq", "model": "m",
                           "results": [{"question": "q"}]}, "groq", "m")
    for bad in ({"provider": "pollinations", "model": "m",
                 "results": [{"question": "q"}]},
                {"provider": "groq", "model": "other",
                 "results": [{"question": "q"}]},
                {"results": [{"question": "q"}]}):
        try:
            check_resume_metadata(bad, "groq", "m")
        except ValueError:
            pass
        else:
            raise AssertionError(f"resume guard accepted {bad!r}")
    print(f"self-test OK: scorer cases {len(cases)}/{len(cases)}, "
          f"answer phrases verified against all {len(QA)} passages, "
          f"resume provenance guard OK")


def check_resume_metadata(payload, provider_name, model):
    """Refuse to resume into a results file from a different run.

    Without this guard, --resume with a different --provider/--model
    would keep old rows but save() would relabel the whole file with the
    new provider/model, silently mixing provenance. Raises ValueError
    with a clear message on mismatch; an empty/absent file is fine.
    """
    rows = (payload or {}).get("results") or []
    if not rows:
        return
    old_provider = (payload or {}).get("provider")
    old_model = (payload or {}).get("model")
    if old_provider is None or old_model is None:
        raise ValueError(
            "existing results file has rows but no provider/model "
            "metadata, so its provenance cannot be verified; refusing "
            "to --resume into it. Use a different --out file.")
    if old_provider != provider_name or old_model != model:
        raise ValueError(
            f"existing results were produced by {old_provider}/{old_model}, "
            f"but this run is {provider_name}/{model}; refusing to mix "
            f"provenance in one file. Re-run with matching "
            f"--provider/--model, or use a different --out file.")


def summarize(rows):
    summary = {}
    for condition in CONDITIONS:
        done = [r for r in rows if condition in r["conditions"]]
        summary[condition] = {
            "n": len(done),
            "exact_match": sum(r["conditions"][condition]["score"]["exact_match"]
                               for r in done),
            "committed": sum(r["conditions"][condition]["score"]["committed"]
                             for r in done),
            "hedged": sum(r["conditions"][condition]["score"]["hedged"]
                          for r in done),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider", choices=sorted(PROVIDERS),
                        default="groq")
    parser.add_argument("--model", default=None,
                        help="override the provider's default model")
    parser.add_argument("--delay", type=float, default=None,
                        help="seconds to wait between calls")
    parser.add_argument("--limit", type=int, default=None,
                        help="only run the first N questions (smoke test; 0 currently means all 12)")
    parser.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "power_of_noise_results.json"))
    parser.add_argument("--resume", action="store_true",
                        help="resume from --out, refusing files whose provider/model metadata does not match this run")
    parser.add_argument("--dry-run", action="store_true",
                        help="print prompts and exit without calling any API")
    parser.add_argument("--self-test", action="store_true",
                        help="run offline scorer checks and exit")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    verify_answers()
    provider = PROVIDERS[args.provider]
    model = args.model or provider["model"]
    delay = provider["default_delay"] if args.delay is None else args.delay
    qa = QA[:args.limit] if args.limit else QA
    answers = ANSWERS[:len(qa)]

    if args.dry_run:
        for (question, gold, distractor), _ in zip(qa, answers):
            for condition, build in CONDITIONS.items():
                print(f"--- {condition} | {question}")
                for msg in build_prompt(question, build(gold, distractor)):
                    print(f"[{msg['role']}] {msg['content']}")
        print(f"\ndry run: {len(qa)} questions x {len(CONDITIONS)} conditions "
              f"= {len(qa) * len(CONDITIONS)} calls would be made "
              f"to {args.provider}/{model}")
        return

    api_key = None
    if provider["key_env"]:
        api_key = os.environ.get(provider["key_env"])
        if not api_key:
            sys.exit(f"No API key: set ${provider['key_env']} in the "
                     f"environment (never hardcode it), or use "
                     f"--provider pollinations for the free endpoint.")

    rows = []
    if args.resume and os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            payload = json.load(f)
        try:
            check_resume_metadata(payload, args.provider, model)
        except ValueError as e:
            sys.exit(f"Cannot resume from {args.out}: {e}")
        rows = payload.get("results", [])
        print(f"resuming: {len(rows)} question rows loaded from {args.out}")
    by_question = {r["question"]: r for r in rows}

    def save():
        payload = {
            "provider": args.provider,
            "model": model,
            "temperature": 0,
            "summary": summarize(rows),
            "results": rows,
        }
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    for (question, gold, distractor), (gold_ans, distr_ans) in zip(qa, answers):
        row = by_question.get(question)
        if row is None:
            row = {"question": question, "gold_answer": gold_ans,
                   "distractor_answer": distr_ans, "conditions": {}}
            rows.append(row)
            by_question[question] = row
        for condition, build in CONDITIONS.items():
            if condition in row["conditions"]:
                print(f"skip (done) {condition:16} {question}")
                continue
            messages = build_prompt(question, build(gold, distractor))
            reply = call_with_retries(provider, model, api_key, messages)
            score = score_answer(reply, gold_ans, distr_ans)
            row["conditions"][condition] = {
                "passages": build(gold, distractor),
                "answer": reply,
                "score": score,
            }
            save()  # incremental: an interrupted run loses nothing
            print(f"{condition:16} {question}\n"
                  f"  reply: {reply!r}  exact={score['exact_match']} "
                  f"committed={score['committed']} hedged={score['hedged']}")
            if delay:
                time.sleep(delay)

    save()
    print(f"\nResults saved to {args.out}")
    print(f"{'condition':16} {'exact-match':12} {'committed':10} hedged")
    for condition, s in summarize(rows).items():
        print(f"{condition:16} {s['exact_match']}/{s['n']:<10} "
              f"{s['committed']}/{s['n']:<8} {s['hedged']}/{s['n']}")


if __name__ == "__main__":
    main()
