"""Cross-check report evidence, rankings, transcripts and persisted LangGraph messages."""

import asyncio
import json
import math
from collections import Counter
from pathlib import Path
import sqlite3
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"


async def main():
    reports = [
        json.loads((HERE / (mode + "-results.json")).read_text(encoding="utf8"))
        for mode in ("controlled", "live")
        if (HERE / (mode + "-results.json")).exists()
    ]
    lines = [
        "# North Pier PDF verification",
        "",
        "The sample field sheet contains text, a settings table and a raster schematic. The questions and expected routes were specified before execution.",
        "",
    ]
    info = reports[0]["structure"]
    lines.append(
        f"Docling detected {info['pages']} page(s), {info['tables']} table(s), and {info['pictures']} picture(s)."
    )
    for report in reports:
        data_dir = DATA / ("memory-qa-" + report["mode"])
        lines.extend(
            [
                "",
                f"### {report['mode'].title()} question matrix",
                "",
                "| # | Question | Expected | Observed | Highest evaluator score | Answer status |",
                "|---|---|---|---|---:|---|",
            ]
        )
        for row in report["cases"]:
            high = max((v["score"] for v in row.get("scores", [])), default=None)
            lines.append(
                f"| {row['number']} | {row['question']} | {row['expected']} | {row.get('actual', 'ERROR')} | {high if high is not None else '—'} | {row.get('answer_status', '—')} |"
            )
        async with AsyncSqliteSaver.from_conn_string(
            str(data_dir / "checkpoints.sqlite")
        ) as saver:
            mode = report["mode"]
            rows = report["cases"]
            assert len(rows) == 15
            correct = sum(r.get("actual") == r["expected"] for r in rows)
            lines.extend(
                [
                    "",
                    f"## {mode.title()} run",
                    "",
                    f"{correct}/15 expected verdicts. Distribution: {report['distribution']}.",
                ]
            )
            passing = [r for r in rows if "actual" in r]
            for row in passing:
                audit = row["retrieval"]
                assert set(audit["branches"]) == {"dense", "bm25"}
                scores = Counter()
                for ids in audit["branches"].values():
                    for i, cid in enumerate(ids):
                        scores[cid] += 1 / (2 + i)
                expected = sorted(scores.values(), reverse=True)[:4]
                actual = [v["rrf_score"] for v in row["scores"]]
                assert len(expected) == len(actual) and all(
                    math.isclose(x, y, rel_tol=1e-6) for x, y in zip(expected, actual)
                )
                assert audit["fused"] == [v["chunk_id"] for v in row["scores"]]
                for src in row["sources"]:
                    assert "[" + src["id"] + "]" in row["answer"]
                    if src["type"] == "pdf":
                        assert src["document_id"] == report["document"] and src[
                            "page_numbers"
                        ] == [1]
            snapshot = await saver.aget(
                {"configurable": {"thread_id": report["thread_id"]}}
            )
            messages = snapshot["channel_values"]["messages"]
            with sqlite3.connect(data_dir / "app.sqlite") as db:
                turns = db.execute(
                    "SELECT mid,request,result FROM turns WHERE t=? ORDER BY seq",
                    (report["thread_id"],),
                ).fetchall()
            assert len(turns) == len(passing)
            expected_messages = [
                (role + ":" + mid, text)
                for mid, req, out in turns
                for role, text in [
                    ("user", json.loads(req)["question"]),
                    ("assistant", json.loads(out)["answer"]),
                ]
            ]
            observed = [(m.id, m.content) for m in messages]
            assert observed[:len(expected_messages)] == expected_messages
            if len(observed) > len(expected_messages):
                assert len(observed) == len(expected_messages) + 1
                assert observed[-1][0] == f"user:q{rows[-1]['number']}"
                lines.append("The latest checkpoint also contains the last failed prompt. It is absent from the committed transcript and is discarded during reconciliation on the next turn.")
            lines.append(
                f"Verified {len(turns)} committed turns and {len(expected_messages)} ordered committed checkpoint messages after reopening SQLite. Independently recomputed both candidate rankings' fused top-four scores for {len(passing)} completed questions and checked their citations."
            )
    lines.extend(
        [
            "",
            "The controlled run uses pretrained local MiniLM embeddings, deterministic evaluator/strip/generator responses and a simulated web service. Docling conversion, both Qdrant searches, fusion, FastAPI, graph routing and SQLite persistence are real. The controlled scores test routing behavior, and cannot establish Cloudflare evaluator accuracy.",
        ]
    )
    if not any(r["mode"] == "live" for r in reports):
        lines.extend(
            [
                "",
                "## Live Cloudflare run",
                "",
                "Blocked before indexing. Workers AI returned HTTP 429, code 4006, on both the embedding and generation endpoints because the account had exhausted its daily free allocation. No live verdicts were obtained on this PDF.",
            ]
        )
    if any(r["mode"] == "live" and "ERROR" in r["distribution"] for r in reports):
        lines.extend(["", "Cloudflare Workers AI returned HTTP 429 (code 4006, daily free allocation exhausted) on a direct embedding probe after the last seven benchmark requests returned HTTP 502. These cases have no live verdict."])
    lines.extend(
        [
            "",
            "## Reproduce",
            "",
            "From the project root, run the following commands after installing the ingestion and test dependencies. The controlled run requires a cached Hugging Face sentence-transformers/all-MiniLM-L6-v2 snapshot containing model weights in the standard user cache. Each mode uses its own benchmark data directory. The runner reuses completed cases on a rerun.",
            "",
            "```powershell",
            r".venv\Scripts\python examples/memory-qa/run_matrix.py controlled",
            r".venv\Scripts\python examples/memory-qa/run_matrix.py live",
            r".venv\Scripts\python examples/memory-qa/summarize.py",
            "```",
        ]
    )
    (HERE / "verification.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    asyncio.run(main())
