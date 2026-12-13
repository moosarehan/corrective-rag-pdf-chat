import io
import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from pypdf import PdfReader
from reportlab.pdfgen.canvas import Canvas

from app.index import validate_pdf
from app.main import create_app
from app.providers import Answer, Keep, Query, Score
from app.settings import Settings


class FixtureReader:
    def read(self, path):
        validate_pdf(path)
        pages = [page.extract_text().strip() for page in PdfReader(path).pages]
        return [
            dict(
                text=text,
                context="Notes\n" + text,
                heading_path=["Notes"],
                page_numbers=[i],
                spans=[[text, i]],
            )
            for i, text in enumerate(pages, 1)
            if text
        ], []


class Fake:
    def __init__(self):
        self.grades = [0.5, 0.2]
        self.calls = []
        self.web = [
            dict(
                title="Layer reference",
                url="https://example.com/layer",
                content="Layer normalization uses feature statistics within one example.",
            )
        ]
        self.invalid = False

    async def embed(self, texts):
        if any("FAILINDEX" in t for t in texts):
            raise RuntimeError()
        return [
            [1.0, 0.0]
            if any(w in t.lower() for w in ["automobile", "vehicle"])
            else [0.0, 1.0]
            for t in texts
        ]

    async def ask(self, schema, instruction, **data):
        self.calls.append((schema, data))
        if schema is Score:
            return dict(
                score=self.grades[
                    (sum(x is Score for x, _ in self.calls) - 1) % len(self.grades)
                ],
                reason="fixture",
            )
        if schema is Keep:
            return dict(keep=True)
        if schema is Query:
            return dict(
                text=data["question"]
                if "history" not in data
                else data["history"][-2]["content"] + " " + data["question"]
            )
        if schema is Answer:
            return dict(
                answer_status="answered",
                answer="Bad [S99]"
                if self.invalid
                else " ".join(
                    v["text"] + " [" + v["id"] + "]" for v in data["evidence"]
                ),
            )

    async def search(self, query):
        self.calls.append(("search", query))
        if self.web is None:
            raise TimeoutError()
        return self.web


def pdf(*pages):
    out = io.BytesIO()
    c = Canvas(out)
    for line in pages:
        c.drawString(40, 700, line)
        c.showPage()
    c.save()
    return out.getvalue()


@contextmanager
def server(path, fake, k=4):
    s = Settings(_env_file=None, data_dir=path, dimensions=2, retrieval_k=k)
    with TestClient(create_app(s, fake, FixtureReader())) as c:
        yield c


def workspace(c):
    return "/api/workspaces/" + c.post("/api/workspaces").json()["workspace_id"]


def upload(c, w, name, *pages):
    return c.post(
        w + "/documents", files={"files": (name, pdf(*pages), "application/pdf")}
    ).json()[0]


def ask(c, w, **kw):
    return c.post(
        w + "/questions",
        json=dict(
            question="Batch normalization vs layer normalization?", debug=True, **kw
        ),
    ).json()


@pytest.mark.parametrize(
    "grades,web,verdict,types",
    [
        ([0.8, 0.4], True, "CORRECT", ["pdf", "pdf"]),
        ([0.1, 0.2], True, "INCORRECT", ["web"]),
        ([0.5, 0.2], True, "AMBIGUOUS", ["pdf", "web"]),
        ([0.5, 0.2], False, "AMBIGUOUS", ["pdf"]),
        ([0.1, 0.2], False, "INCORRECT", []),
    ],
)
def test_routes(tmp_path, grades, web, verdict, types):
    f = Fake()
    f.grades = grades
    with server(tmp_path, f) as c:
        w = workspace(c)
        d = upload(
            c,
            w,
            "notes.pdf",
            "Batch normalization uses batch statistics",
            "Other notes",
        )
        assert d["status"] == "indexed"
        result = ask(c, w, allow_web=web)
        assert result["verdict"] == verdict
        generated = [v for k, v in f.calls if k is Answer]
        items = generated[0]["evidence"] if generated else []
        assert [v["type"] for v in items] == types
        assert result["sources"] == items
        if types == ["pdf", "web"]:
            assert items[0]["text"] == "Batch normalization uses batch statistics"
            assert items[0]["page_numbers"] == [1]
            assert items[1]["text"] == f.web[0]["content"]
        for item in items:
            if item["type"] == "pdf":
                assert (
                    item["document_id"] == d["document_id"]
                    and item["filename"] == "notes.pdf"
                )
                assert item["page_numbers"] in ([1], [2])
            else:
                assert item["url"] == f.web[0]["url"]
        assert any(k == "search" for k, _ in f.calls) == ("web" in types)


@pytest.mark.parametrize("score", [0.3, 0.7])
def test_boundary(tmp_path, score):
    f = Fake()
    f.grades = [score]
    with server(tmp_path, f) as c:
        w = workspace(c)
        upload(c, w, "one.pdf", "A definition")
        r = ask(c, w)
        assert r["verdict"] == "AMBIGUOUS" and len(r["sources"]) == 1


@pytest.mark.parametrize("n", [1.2, float("nan"), math.inf])
def test_invalid(n):
    with pytest.raises(ValidationError):
        Score(score=n, reason="test")


@pytest.mark.parametrize("grade,web", [(0.5, []), (0.1, None), (0.5, None)])
def test_unavailable(tmp_path, grade, web):
    f = Fake()
    f.web, f.grades = web, [grade]
    with server(tmp_path, f) as c:
        w = workspace(c)
        upload(c, w, "a.pdf", "Batch statistics")
        r = ask(c, w, allow_web=True)
        assert r["web_status"] == ("failed" if web is None else "no_results")
        assert bool(r["sources"]) == (grade == 0.5)


def test_resume_and_isolation(tmp_path):
    f = Fake()
    with server(tmp_path, f) as c:
        w, other = workspace(c), workspace(c)
        doc = upload(c, w, "a.pdf", "Batch normalization uses batch statistics")
        assert upload(c, w, "bad.pdf", "FAILINDEX")["status"] == "failed"
        assert ask(c, other)["verdict_reason"] == "No local chunks were retrieved."
        assert not any(k is Score for k, _ in f.calls)
        tid = c.post(w + "/threads", json={"title": "Chat"}).json()["thread_id"]
        url = w + "/threads/" + tid + "/messages"
        body = dict(question="Describe batch normalization", client_message_id="first")
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda _: c.post(url, json=body).json(), range(2)))
        assert results[0] == results[1] and results[0]["sources"]
        assert len(c.get(url).json()) == 2
        assert c.get(url.replace(w, other)).status_code == 404
        assert c.post(url.replace(w, other), json=body).status_code == 404
    with server(tmp_path, f) as c:
        assert c.get(url).json()[1]["sources"] == results[0]["sources"]
        assert c.post(url, json=body).json() == results[0]
        assert c.post(url, json=dict(body, question="changed")).status_code == 409
        second = c.post(w + "/threads").json()["thread_id"]
        assert c.get(w + "/threads/" + second + "/messages").json() == []
        independent = w + "/threads/" + second + "/messages"
        assert (
            c.post(independent, json=dict(body, question="Separate topic")).status_code
            == 200
        )
        assert c.get(independent).json()[0]["content"] == "Separate topic"
        assert len(c.get(url).json()) == 2
        c.delete(w + "/documents/" + doc["document_id"])
        r = c.post(
            url, json=dict(question="How does it work?", client_message_id="second")
        ).json()
        assert r["sources"] == [] and r["answer_status"] == "insufficient_evidence"
        assert [v["history"] for k, v in f.calls if k is Query and "history" in v][-1][
            0
        ]["content"] == body["question"]
        assert len(c.get(url).json()) == 4
        assert len(c.get(independent).json()) == 2


def test_hybrid(tmp_path):
    f = Fake()
    f.grades = [0.8]
    with server(tmp_path, f, k=1) as c:
        w = workspace(c)
        upload(c, w, "other.pdf", "Background filler")
        upload(c, w, "vehicle.pdf", "An automobile requires servicing")
        upload(c, w, "code.pdf", "Replacement code QX971")
        for q, name in [("QX971", "code.pdf"), ("vehicle", "vehicle.pdf")]:
            r = c.post(w + "/questions", json={"question": q}).json()
            assert r["sources"][0]["filename"] == name
        f.invalid = True
        assert ask(c, w)["sources"] == []


def test_provider_error(tmp_path):
    f = Fake()
    f.grades = [float("nan")]
    with server(tmp_path, f) as c:
        w = workspace(c)
        upload(c, w, "a.pdf", "some text")
        assert c.post(w + "/questions", json={"question": "why?"}).status_code == 502
        assert sum(k is Score for k, _ in f.calls) == 2


def test_web_search_precedes_strip_filtering(tmp_path):
    class StripJudge(Fake):
        async def ask(self, schema, instruction, **data):
            decision = await super().ask(schema, instruction, **data)
            if schema is Keep:
                return {"keep": data["passage"] != "Discard this."}
            return decision

    f = StripJudge()
    f.web[0]["content"] = "First fact. Discard this. Second fact."
    with server(tmp_path, f) as c:
        w = workspace(c)
        upload(
            c,
            w,
            "notes.pdf",
            "Batch normalization uses batch statistics.",
            "Irrelevant appendix.",
        )
        result = ask(c, w, allow_web=True)
        assert result["verdict"] == "AMBIGUOUS"
        calls = [kind for kind, _ in f.calls]
        assert (
            calls.index(Query)
            < calls.index("search")
            < calls.index(Keep)
            < calls.index(Answer)
        )
        strips = [args["passage"] for kind, args in f.calls if kind is Keep]
        assert strips == [
            "Batch normalization uses batch statistics.",
            "First fact.",
            "Discard this.",
            "Second fact.",
        ]
        assert result["sources"][1]["text"] == "First fact.\nSecond fact."


def test_document_scope_and_duplicate_upload(tmp_path):
    f = Fake()
    f.grades = [0.9]
    with server(tmp_path, f) as c:
        w = workspace(c)
        data = pdf("short definition")

        def send(name):
            return c.post(
                w + "/documents", files={"files": (name, data, "application/pdf")}
            ).json()[0]

        first = send("original.pdf")
        assert send("renamed.pdf")["document_id"] == first["document_id"]
        second = upload(c, w, "other.pdf", "another definition")
        result = c.post(
            w + "/questions",
            json={"question": "definition", "document_ids": [second["document_id"]]},
        ).json()
        assert [x["filename"] for x in result["sources"]] == ["other.pdf"]
        invalid = c.post(
            w + "/documents", files={"files": ("bad.pdf", b"broken", "application/pdf")}
        ).json()[0]
        assert invalid["status"] == "failed" and "corrupt" in invalid["error"]
