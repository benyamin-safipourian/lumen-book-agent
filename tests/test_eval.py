import httpx
import openai
import pytest

from app.agent.llm import Reply, ToolCall
from eval import run_eval
from eval.run_eval import right_chunks, search_scores


def test_scores_of_a_ranked_list():
    s = search_scores(["a", "b", "c"], {"b", "z"})
    assert s["hit"] == 1.0 and s["mrr"] == 0.5 and s["rank"] == 2 and s["recall"] == 0.5
    assert 0 < s["ndcg"] < 1
    assert search_scores(["b", "z"], {"b", "z"})["ndcg"] == pytest.approx(1.0)
    miss = search_scores(["a"], {"b"})
    assert miss["hit"] == 0.0 and miss["mrr"] == 0.0 and miss["rank"] is None


def test_an_anchor_finds_its_chunk_by_page_and_text():
    chunks = [{"id": "1", "pages": [38], "core": "در بخش دهلیزی گوش داخلی سه مجرای نیم\u200cدایره\u200cای وجود دارد."},
              {"id": "2", "pages": [40], "core": "سه مجرای نیم\u200cدایره\u200cای"}]
    q = {"id": "q", "relevant": [{"page": 38, "text": "سه مجرای نیم دایره\u200cای"}]}
    assert right_chunks(q, chunks) == {"1"}  # same words with a space for the ZWNJ; page 40 does not count
    with pytest.raises(ValueError, match="matches no chunk"):
        right_chunks({"id": "q", "relevant": [{"page": 38, "text": "فتوسنتز"}]}, chunks)


def test_an_error_of_the_llm_does_not_lose_the_other_answers(monkeypatch):
    class Engine:
        def books(self):
            return ["b"]

    def llm(messages, tools, timeout):
        if messages[-1]["content"] == "broken":
            raise openai.APIError("no credit", httpx.Request("POST", "http://llm"), body=None)
        return Reply("", [ToolCall("a", "ask_student", {"question": "which part?"})])

    monkeypatch.setattr(run_eval, "open_search", Engine)
    monkeypatch.setattr("app.agent.llm.openai_llm", lambda: llm)
    monkeypatch.setattr(run_eval.time, "sleep", lambda seconds: None)
    questions = [{"id": "good", "case": 5, "book": "b", "question": "this?"}, {"id": "bad", "case": 5, "book": "b", "question": "broken"}]
    good, bad = run_eval.run(questions, agent=True)["questions"]
    assert good["asked_ok"] and "error" not in good
    assert "no credit" in bad["error"] and "answer" not in bad
