# The agent: one image for both services of docker-compose.yml (the API and the ingest worker), D71.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_HTTP_TIMEOUT=600 \
    HF_HOME=/opt/hf \
    PDFTOTEXT=/usr/local/bin/pdftotext

# pdftotext of Xpdf, never Poppler's (`poppler-utils`): Poppler's breaks lam-alef (D61). The reader refuses it.
# Xpdf's Linux build needs libfontconfig.
RUN apt-get update && apt-get install -y --no-install-recommends libfontconfig1 && rm -rf /var/lib/apt/lists/*
ARG XPDF_VERSION=4.06
RUN python - <<'PY'
import io, os, tarfile, urllib.request
version = os.environ["XPDF_VERSION"]
data = urllib.request.urlopen(f"https://dl.xpdfreader.com/xpdf-tools-linux-{version}.tar.gz", timeout=300).read()
with tarfile.open(fileobj=io.BytesIO(data)) as tar:
    member = tar.getmember(f"xpdf-tools-linux-{version}/bin64/pdftotext")
    with open("/usr/local/bin/pdftotext", "wb") as out:
        out.write(tar.extractfile(member).read())
os.chmod("/usr/local/bin/pdftotext", 0o755)
PY
RUN pdftotext -v 2>&1 | grep -qi "glyph & cog"

RUN pip install --no-cache-dir uv==0.11.17
WORKDIR /app

# The libraries first, so a change of the code does not download them again. The cache mounts keep the
# downloads outside the image (1.5 GB less) and outlive the layers, which Docker drops when its cache is full.
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project

# Docling's layout model in the image: the first upload does not wait for a download, and the
# services need no internet (HF_HUB_OFFLINE). The same repo and revision Docling asks for.
# Before the code, so a change of the code does not download it again.
RUN --mount=type=cache,target=/root/.cache/hf \
    HF_HOME=/root/.cache/hf uv run --no-sync python -c "from huggingface_hub import snapshot_download; snapshot_download('docling-project/docling-layout-heron', revision='main')" \
    && cp -a /root/.cache/hf /opt/hf
ENV HF_HUB_OFFLINE=1

COPY app ./app
COPY models ./models
COPY scripts ./scripts
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev

EXPOSE 8100
CMD ["uv", "run", "--no-sync", "uvicorn", "app.api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8100", "--workers", "2"]
