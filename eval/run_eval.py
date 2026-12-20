"""Scores the search (and with --agent, the agent) on the fixed questions of eval/questions.jsonl.

Each question names its right passages once, by page and a short sentence of the book ("anchor"), not by chunk
id, so the labels survive a new chunker. A chunk is right when its core contains an anchor (compared as search
tokens, the one pipeline of D62) and covers its page. Search scores need no LLM: Hit@6, MRR@10, Recall@6, nDCG@6.

    uv run python -m eval.run_eval                     # search only, a few seconds
    uv run python -m eval.run_eval --agent             # also ask the agent (DeepSeek, about 30 s a question)
    uv run python -m eval.run_eval --save bm25-v0      # keep the result in eval/results/bm25-v0.json
    uv run python -m eval.run_eval --compare bm25-v0   # print the change against a saved result
"""

import argparse
import json
import math
import sys
from pathlib import Path

from app.analysis.pipeline import lexical_tokens
from app.search import open_search

EVAL = Path(__file__).parent
QUESTIONS = EVAL / "questions.jsonl"
RESULTS = EVAL / "results"
BOOKS = EVAL.parent / "data" / "books"
K = 6
MRR_DEPTH = 10


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def contains(tokens: list[str], part: list[str]) -> bool:
    n = len(part)
    return n > 0 and any(tokens[i:i + n] == part for i in range(len(tokens) - n + 1))


def right_chunks(question: dict, chunks: list[dict]) -> set[str]:
    """Ids of the chunks that hold one of the question's anchors. An anchor that matches no chunk is a broken label."""
    found = set()
    for label in question.get("relevant", []):
        anchor = lexical_tokens(label["text"])
        ids = {c["id"] for c in chunks if label["page"] in c["pages"] and contains(lexical_tokens(c["core"]), anchor)}
        if not ids:
            raise ValueError(f"{question['id']}: anchor on page {label['page']} matches no chunk: {label['text']}")
        found |= ids
    return found


def search_scores(ranked: list[str], right: set[str]) -> dict:
    """Scores of one ranked list of chunk ids (best first) against the right ones."""
    ranks = [i for i, cid in enumerate(ranked[:MRR_DEPTH], 1) if cid in right]
    top = [cid in right for cid in ranked[:K]]
    dcg = sum(1 / math.log2(i + 1) for i, ok in enumerate(top, 1) if ok)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(right), K) + 1))
    return {"hit": float(any(top)), "mrr": 1 / ranks[0] if ranks else 0.0,
            "recall": sum(top) / len(right), "ndcg": dcg / ideal, "rank": ranks[0] if ranks else None}


def run(questions: list[dict], agent: bool = False) -> dict:
    engine = open_search()
    chunks = {}
    rows = []
    llm = None
    for q in questions:
        row = {"id": q["id"], "case": q["case"]}
        if q.get("relevant"):
            if q["book"] not in chunks:
                chunks[q["book"]] = json.loads((BOOKS / q["book"] / "chunks.json").read_text(encoding="utf-8"))["chunks"]
            right = right_chunks(q, chunks[q["book"]])
            ranked = [h.chunk_id for h in engine.search(q["book"], q["question"], k=MRR_DEPTH)]
            row.update(search_scores(ranked, right))
        if agent:
            from app.agent.agent import answer
            from app.agent.llm import openai_llm
            llm = llm or openai_llm()
            result = answer(q["question"], q["book"], engine, llm)
            row["answer"] = result.text
            row["cited"] = [{"chunk": s.hit.chunk_id, "pages": s.hit.pages} for s in result.sources]
            row["found"] = result.found
            if q.get("found") is not None:
                row["found_ok"] = result.found == q["found"]
            if q.get("relevant"):
                row["cited_ok"] = any(s.hit.chunk_id in right for s in result.sources)
        rows.append(row)
        print(f"{q['id']:>8}  " + "  ".join(f"{k}={v}" for k, v in row.items() if k not in ("id", "answer", "cited")), file=sys.stderr)
    return {"summary": summary(rows), "questions": rows}


def summary(rows: list[dict]) -> dict:
    out = {}
    for name in ("hit", "mrr", "recall", "ndcg", "found_ok", "cited_ok"):
        values = [float(r[name]) for r in rows if name in r]
        if values:
            out[name] = {"mean": round(sum(values) / len(values), 3), "n": len(values)}
    return out


def show(result: dict, before: dict | None = None) -> None:
    names = {"hit": f"Hit@{K}", "mrr": f"MRR@{MRR_DEPTH}", "recall": f"Recall@{K}", "ndcg": f"nDCG@{K}",
             "found_ok": "found / not found right", "cited_ok": "cited a right page"}
    for key, s in result["summary"].items():
        line = f"{names[key]:<24} {s['mean']:.3f}  (n={s['n']})"
        if before and key in before["summary"]:
            old = before["summary"][key]["mean"]
            line += f"   before {old:.3f}  {'+' if s['mean'] >= old else ''}{s['mean'] - old:.3f}"
        print(line)
    if before:
        old = {r["id"]: r for r in before["questions"]}
        for r in result["questions"]:
            o = old.get(r["id"])
            if o and "mrr" in r and "mrr" in o and r["mrr"] != o["mrr"]:
                print(f"  {r['id']}: rank {o['rank']} -> {r['rank']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", action="store_true", help="also ask the agent (calls the LLM of .env)")
    parser.add_argument("--save", metavar="NAME", help="save the result as eval/results/NAME.json")
    parser.add_argument("--compare", metavar="NAME", help="compare with eval/results/NAME.json")
    args = parser.parse_args()
    before = json.loads((RESULTS / f"{args.compare}.json").read_text(encoding="utf-8")) if args.compare else None
    result = run(load_questions(), agent=args.agent)
    show(result, before)
    if args.save:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / f"{args.save}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
