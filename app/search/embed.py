"""Text to vectors with multilingual-e5-small, run on our own machine (D30, D73): no API, no cost per question.

* EMBED_URL set (Docker): one Text Embeddings Inference server (Hugging Face's, a container of
  docker-compose.yml) holds the model, and the API and the worker ask it over HTTP. One copy in RAM
  however many processes search.
* No EMBED_URL (a laptop without Docker, the eval): the full model in PyTorch in this process,
  about 1.1 GB of RAM, loaded on the first call.

A vector has 384 numbers and length 1 either way, so a dot product is a cosine.
"""

import http.client
import json
import os
import urllib.request
from functools import lru_cache

MODEL = "intfloat/multilingual-e5-small"
DIM = 384
MAX_TOKENS = 512  # the model's limit; a chunk is at most about 400 tokens (D48)
BATCH = 8


class EmbedServiceDown(ConnectionError):
    """The embedding server (EMBED_URL) did not answer. Never raised by the model in this process."""


@lru_cache(maxsize=1)
def _model():
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(int(os.environ.get("EMBED_THREADS", "2")))
    return AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL).eval()


def _embed(texts: list[str], timeout: float = 120) -> list[list[float]]:
    url = os.environ.get("EMBED_URL")
    if url:
        vectors = []
        for i in range(0, len(texts), BATCH):
            body = json.dumps({"inputs": texts[i:i + BATCH], "normalize": True, "truncate": True}).encode()
            request = urllib.request.Request(url.rstrip("/") + "/embed", body, {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    vectors += json.load(response)
            except (OSError, http.client.HTTPException) as error:  # refused, timed out, an HTTP error, cut off
                raise EmbedServiceDown(f"{url}: {error}") from error
        return vectors
    import torch

    tokenizer, model = _model()
    vectors = []
    with torch.inference_mode():
        for i in range(0, len(texts), BATCH):
            batch = tokenizer(texts[i:i + BATCH], max_length=MAX_TOKENS, truncation=True, padding=True, return_tensors="pt")
            out = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            mean = (out * mask).sum(1) / mask.sum(1)  # mean pooling, as e5 was trained
            vectors += torch.nn.functional.normalize(mean, dim=-1).tolist()
    return vectors


def embed_passages(texts: list[str]) -> list[list[float]]:
    """Vectors of book chunks. e5 needs the "passage: " and "query: " prefixes to match them well."""
    return _embed(["passage: " + t for t in texts])


def embed_query(question: str) -> list[float]:
    return _embed(["query: " + question], timeout=10)[0]  # a student is waiting
