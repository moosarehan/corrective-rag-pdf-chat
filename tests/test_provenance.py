from types import SimpleNamespace
import os

import pytest
from app.index import Reader
from app.settings import Settings
from test_backend import pdf


@pytest.mark.skipif(os.getenv("DOCLING_SMOKE") != "1", reason="requires Docling model artifacts")
def test_production_pdf_upload(tmp_path):
    from fastapi.testclient import TestClient
    from app.main import create_app
    from test_backend import Fake, workspace, upload, ask

    fake = Fake()
    fake.grades = [0.5]
    settings = Settings(data_dir=tmp_path, dimensions=2)
    with TestClient(create_app(settings, fake)) as client:
        w = workspace(client)
        doc = upload(client, w, "normalization.pdf", "Batch normalization uses batch statistics.")
        assert doc["status"] == "indexed", doc
        result = ask(client, w, allow_web=True)
        assert [item["type"] for item in result["sources"]] == ["pdf", "web"]
        assert result["sources"][0]["page_numbers"] == [1]


def test_structured_chunking(tmp_path):
    pytest.importorskip("docling")
    from docling_core.types.doc import DoclingDocument, ProvenanceItem, BoundingBox
    from docling_core.types.doc.labels import DocItemLabel
    from docling.chunking import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import (
        HuggingFaceTokenizer,
    )
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    doc = DoclingDocument(name="guide")
    heading = doc.add_heading(text="Servicing", level=1)
    for page, text in enumerate(["Inspect the filter.", "Replace the seal."], 1):
        doc.add_text(
            label=DocItemLabel.TEXT,
            text=text,
            parent=heading,
            prov=ProvenanceItem(
                page_no=page,
                charspan=(0, len(text)),
                bbox=BoundingBox(l=1, t=12, r=10, b=2),
            ),
        )
    base = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    base.pre_tokenizer = Whitespace()
    tokenizer = HuggingFaceTokenizer(
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=base, unk_token="[UNK]"),
        max_tokens=64,
    )
    reader = Reader(Settings())
    reader.chunker = HybridChunker(tokenizer=tokenizer)
    reader.converter = SimpleNamespace(
        convert=lambda path: SimpleNamespace(document=doc)
    )
    path = tmp_path / "guide.pdf"
    path.write_bytes(pdf("Inspect the filter.", "Replace the seal."))
    chunks, _ = reader.read(path)
    assert any(c["page_numbers"] == [1, 2] for c in chunks)
    assert (
        "Servicing" in chunks[0]["context"] and "Servicing" in chunks[0]["heading_path"]
    )
    assert ["Replace the seal.", 2] in chunks[0]["spans"]
