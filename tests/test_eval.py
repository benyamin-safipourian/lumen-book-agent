import pytest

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
