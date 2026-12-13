"""Run both a controlled routing matrix and an unforced live matrix against the same indexed PDF."""

import argparse
import asyncio
from collections import Counter
from contextlib import ExitStack
from functools import cached_property
import os
import json
import math
from pathlib import Path
import sqlite3
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from app.index import Reader
from app.main import create_app
from app.providers import Answer, Keep, Providers, Query, Score
from app.settings import Settings

HERE = Path(__file__).parent
CASES = json.loads((HERE / "questions.json").read_text())
settings = None
source = HERE / "north-pier.pdf"


class InspectReader(Reader):
    @cached_property
    def chunker(self):
        delegate = super().chunker

        class Inspect:
            contextualize = delegate.contextualize

            def chunk(self, dl_doc):
                self.counts = {
                    "pages": len(dl_doc.pages),
                    "pictures": len(dl_doc.pictures),
                    "tables": len(dl_doc.tables),
                }
                return delegate.chunk(dl_doc=dl_doc)

        return Inspect()


class LocalDense:
    """Mean-pooled, unit-normalized pretrained MiniLM embeddings for offline testing."""

    @cached_property
    def model_and_tokenizer(self):
        from transformers import AutoModel, AutoTokenizer
        from huggingface_hub import snapshot_download

        model_path = snapshot_download(
            "sentence-transformers/all-MiniLM-L6-v2",
            cache_dir=str(Path.home() / ".cache/huggingface/hub"),
            local_files_only=True,
        )
        return AutoModel.from_pretrained(
            model_path
        ).eval(), AutoTokenizer.from_pretrained(model_path)

    def vectors(self, texts):
        import torch

        model, tokenizer = self.model_and_tokenizer
        batch = tokenizer(
            texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
        )
        with torch.inference_mode():
            states = model(**batch).last_hidden_state
            mask = batch.attention_mask.unsqueeze(-1)
            return torch.nn.functional.normalize(
                (states * mask).sum(1) / mask.sum(1), dim=1
            ).tolist()

    async def embed(self, texts):
        return await asyncio.to_thread(self.vectors, texts)


class Controlled(LocalDense, Providers):
    """Test double for model decisions and web results. Uses real pretrained MiniLM embeddings."""

    case = None

    async def ask(self, schema, instruction, **data):
        route, question, fact = self.case
        if schema is Query:
            return Query(text=question.replace("its sensor", "North Pier's sensor"))
        if schema is Score:
            hit = bool(fact) and fact.casefold() in data["passage"].casefold()
            score = (0.92 if route == "CORRECT" else 0.5) if hit else 0.1
            return Score(score=score, reason="Controlled expected-fact match")
        if schema is Keep:
            return Keep(
                keep=(fact and fact.casefold() in data["passage"].casefold())
                or data["passage"].startswith("Fixture:")
            )
        return Answer(
            answer_status="answered",
            answer=" ".join(
                f"{item['text']} [{item['id']}]" for item in data["evidence"]
            ),
        )

    async def search(self, query):
        return [
            {
                "title": "Synthetic external reference",
                "url": "https://example.org/fixture",
                "content": "Fixture: external comparison or reference information.",
            }
        ]


def fixture(mode, provider):
    metadata_path = settings.data_dir / "fixture.json"
    if metadata_path.exists():
        return json.loads(metadata_path.read_text())
    reader = InspectReader(settings)
    with TestClient(create_app(settings, providers=provider, reader=reader)) as c:
        workspace = c.post("/api/workspaces").json()["workspace_id"]
        base = f"/api/workspaces/{workspace}"
        with source.open("rb") as pdf:
            doc = c.post(
                base + "/documents",
                files={"files": (source.name, pdf, "application/pdf")},
            ).json()[0]
        if doc["status"] != "indexed":
            raise RuntimeError(doc)
        info = dict(
            workspace=workspace,
            document=doc["document_id"],
            structure=reader.chunker.counts,
        )
        metadata_path.write_text(json.dumps(info))
        return info


def matrix(mode, info, provider):
    base = "/api/workspaces/" + info["workspace"]
    report = HERE / (mode + "-results.json")
    results = []
    audit = []
    original = QdrantClient.query_points

    def inspect(client, collection, **kwargs):
        result = original(client, collection, **kwargs)
        branches = {}
        for branch in kwargs["prefetch"]:
            assert branch.filter == kwargs["query_filter"]
            branch_hits = original(
                client,
                collection,
                query=branch.query,
                using=branch.using,
                query_filter=branch.filter,
                limit=branch.limit,
            ).points
            branches[branch.using] = [str(p.id) for p in branch_hits]
        assert set(branches) == {"dense", "bm25"}
        totals = Counter()
        for ids in branches.values():
            for position, key in enumerate(ids):
                totals[key] += 1 / (2 + position)
        for hit in result.points:
            assert math.isclose(hit.score, totals[str(hit.id)], rel_tol=1e-6)
            assert (
                hit.payload["document_id"] == info["document"]
                and hit.payload["workspace_id"] == info["workspace"]
            )
        audit.append(dict(branches=branches, fused=[str(p.id) for p in result.points]))
        return result

    # Resume a partial benchmark with its original thread and idempotency keys.
    previous = json.loads(report.read_text()) if report.exists() else {}
    same = previous.get("document") == info["document"]
    if same:
        for row in previous["cases"]:
            if "actual" not in row:
                break
            results.append(row)

    def persist():
        report.write_text(
            json.dumps(
                dict(
                    mode=mode,
                    **info,
                    thread_id=thread,
                    cases=results,
                    distribution=dict(
                        Counter(x.get("actual", "ERROR") for x in results)
                    ),
                ),
                indent=2,
            ),
            encoding="utf-8",
        )

    with patch.object(QdrantClient, "query_points", inspect):
        for start, end in [(0, 5), (5, 15)]:
            # Reopen the app, checkpoint DB and embedded vector store between blocks.
            with TestClient(create_app(settings, providers=provider)) as c:
                if start == 0:
                    thread = (
                        previous["thread_id"]
                        if same
                        else c.post(
                            base + "/threads", json={"title": mode + " matrix"}
                        ).json()["thread_id"]
                    )
                url = base + "/threads/" + thread + "/messages"
                for i in range(start, end):
                    if i < len(results):
                        continue
                    case = CASES[i]
                    if provider:
                        provider.case = case
                    # Exercise permitted web paths, and the disabled/abstention path.
                    web = (i in (5, 10)) if mode == "live" else (5 <= i < 11)
                    payload = dict(
                        question=case[1],
                        document_ids=[info["document"]],
                        debug=True,
                        client_message_id=f"q{i + 1}",
                        allow_web=web,
                    )
                    response = c.post(url, json=payload)
                    row = dict(
                        number=i + 1, expected=case[0], question=case[1], allow_web=web
                    )
                    if response.status_code == 200:
                        r = response.json()
                        row.update(
                            actual=r["verdict"],
                            answer=r["answer"],
                            answer_status=r["answer_status"],
                            web_status=r["web_status"],
                            counts=r["evidence_counts"],
                            sources=r["sources"],
                            scores=r["debug"]["scores"],
                            retrieval=audit[-1] if audit else None,
                        )
                    else:
                        row.update(error=response.json(), status=response.status_code)
                    results.append(row)
                    persist()
                    print(mode, i + 1, row.get("actual", row.get("error")), flush=True)

        with sqlite3.connect(settings.data_dir / "app.sqlite") as db:
            count = db.execute(
                "select count(*) from turns where t=?", (thread,)
            ).fetchone()[0]
        assert count == sum("actual" in r for r in results)
        if mode == "controlled":
            assert all(r.get("actual") == r["expected"] for r in results), (
                "See controlled-results.json"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=["live", "controlled", "both"], default="both", nargs="?"
    )
    choice = parser.parse_args().mode
    for mode in ["controlled", "live"] if choice == "both" else [choice]:
        options = (
            dict(embedding_model="local/all-MiniLM-L6-v2", dimensions=384)
            if mode == "controlled"
            else {}
        )
        settings = Settings(
            data_dir=ROOT / "data" / ("memory-qa-" + mode), web_limit=1, **options
        )
        provider = Controlled(settings) if mode == "controlled" else None
        info = fixture(mode, provider)
        print("Docling:", info["structure"], flush=True)
        matrix(mode, info, provider)
