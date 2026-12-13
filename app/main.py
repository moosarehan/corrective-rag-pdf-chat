import asyncio
import hashlib
import json
import logging
import sqlite3
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi.responses import StreamingResponse
from .streaming import sink
from fastapi import APIRouter, FastAPI, File, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, ConfigDict, Field
from .graph import build
from .index import ConversionError, Index, Reader
from .providers import Providers
from .settings import Settings


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=1, max_length=10000)
    allow_web: bool = False
    debug: bool = False
    document_ids: list[str] | None = None


class Message(Question):
    client_message_id: str = Field(min_length=1, max_length=128)


class Thread(BaseModel):
    title: str = Field(default="New chat", min_length=1, max_length=200)


def now():
    return datetime.now(timezone.utc).isoformat()


def create_app(settings=None, providers=None, reader=None):
    s = settings or Settings()
    reader = reader or Reader(s)
    provider = providers or Providers(s)

    @asynccontextmanager
    async def lifespan(app):
        nonlocal db, index, graph, locks
        locks = defaultdict(asyncio.Lock)
        s.data_dir.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(s.data_dir / "app.sqlite", isolation_level=None)
        db.row_factory = sqlite3.Row
        db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS config(signature TEXT);
        CREATE TABLE IF NOT EXISTS workspaces(id TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS docs(id TEXT PRIMARY KEY,w TEXT,name TEXT,hash TEXT,status TEXT,
          error TEXT,skipped TEXT DEFAULT '[]',chunks TEXT DEFAULT '[]');
        CREATE UNIQUE INDEX IF NOT EXISTS active_hash ON docs(w,hash) WHERE status='indexed';
        CREATE TABLE IF NOT EXISTS threads(id TEXT PRIMARY KEY,w TEXT,title TEXT,created_at TEXT,updated_at TEXT);
        CREATE TABLE IF NOT EXISTS turns(seq INTEGER PRIMARY KEY,t TEXT,mid TEXT,request TEXT,result TEXT,
          created_at TEXT, UNIQUE(t,mid));
        """)
        signature = json.dumps(
            [
                s.embedding_model,
                s.dimensions,
                s.bm25_k1,
                s.bm25_b,
                s.bm25_avg_length,
                s.tokenizer,
                s.token_budget,
            ]
        )
        prior = db.execute("SELECT signature FROM config").fetchone()
        if prior and prior[0] != signature:
            db.close()
            raise RuntimeError(
                "Index configuration changed. Restore prior settings or use a new DATA_DIR."
            )
        if not prior:
            db.execute("INSERT INTO config VALUES(?)", (signature,))
        index = Index(s)
        try:
            for row in db.execute("SELECT * FROM docs"):
                if row["status"] == "indexed":
                    chunks = json.loads(row["chunks"])
                    count = index.client.count(
                        index.name, index.scope(row["w"], [row["id"]]), exact=True
                    ).count
                    if count != len(chunks):
                        await index.add(
                            chunks, row["w"], row["id"], row["name"], provider
                        )
                else:
                    index.remove(row["w"], row["id"])
                    (s.data_dir / (row["id"] + ".pdf")).unlink(missing_ok=True)
            db.execute(
                "UPDATE docs SET status='failed',error='Interrupted during upload' WHERE status='indexing'"
            )
            async with AsyncSqliteSaver.from_conn_string(
                str(s.data_dir / "checkpoints.sqlite")
            ) as saver:
                await saver.setup()
                graph = build(s, index, provider, saver)
                yield
        finally:
            index.client.close()
            db.close()
            if providers is None:
                await provider.client.aclose()

    db = index = graph = locks = None
    api = FastAPI(lifespan=lifespan, title="PDF Corrective RAG")
    api.add_middleware(
        CORSMiddleware,
        allow_origins=s.allowed_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    router = APIRouter(prefix="/api/workspaces/{workspace_id}")

    @api.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse(
            {
                "error": "Invalid request",
                "fields": [list(e["loc"]) for e in exc.errors()],
            },
            422,
        )

    @api.exception_handler(HTTPException)
    async def http_error(request, exc):
        return JSONResponse({"error": exc.detail}, exc.status_code)

    def workspace(w):
        if not db.execute("SELECT 1 FROM workspaces WHERE id=?", (w,)).fetchone():
            raise HTTPException(404, "Unknown workspace")

    def thread(w, t):
        if not db.execute(
            "SELECT 1 FROM threads WHERE id=? AND w=?", (t, w)
        ).fetchone():
            raise HTTPException(404, "Unknown thread")

    @api.get("/health")
    async def health():
        return {"status": "ok"}

    @api.post("/api/workspaces", status_code=201)
    async def create_workspace():
        w = str(uuid4())
        db.execute("INSERT INTO workspaces VALUES(?)", (w,))
        return {"workspace_id": w}

    def doc_info(row):
        return dict(
            document_id=row["id"],
            filename=row["name"],
            status=row["status"],
            error=row["error"],
            skipped_pages=json.loads(row["skipped"]),
        )

    @router.get("/documents")
    async def documents(workspace_id: str):
        workspace(workspace_id)
        return [
            doc_info(r)
            for r in db.execute(
                "SELECT * FROM docs WHERE w=? AND status!='deleted'", (workspace_id,)
            )
        ]

    @router.post("/documents")
    async def upload(workspace_id: str, files: list[UploadFile] = File(...)):
        w = workspace_id
        workspace(w)
        if len(files) > s.max_files:
            raise HTTPException(413, "Too many files")
        results = []
        async with locks[w]:
            for file in files:
                data = await file.read(s.max_file_bytes + 1)
                digest = hashlib.sha256(data).hexdigest()
                old = db.execute(
                    "SELECT * FROM docs WHERE w=? AND hash=? AND status='indexed'",
                    (w, digest),
                ).fetchone()
                if old:
                    results.append(doc_info(old))
                    continue
                d = str(uuid4())
                filename = Path(file.filename or "document.pdf").name
                db.execute(
                    "INSERT INTO docs(id,w,name,hash,status) VALUES(?,?,?,?,'indexing')",
                    (d, w, filename, digest),
                )
                path = s.data_dir / (d + ".pdf")
                try:
                    if len(data) > s.max_file_bytes:
                        raise ConversionError("File exceeds upload size limit.")
                    path.write_bytes(data)
                    rows, skipped = await asyncio.to_thread(reader.read, path)
                    if not rows:
                        raise ConversionError("No usable text after OCR.")
                    await index.add(rows, w, d, filename, provider)
                    db.execute(
                        "UPDATE docs SET status='indexed',chunks=?,skipped=? WHERE id=?",
                        (json.dumps(rows), json.dumps(skipped), d),
                    )
                except Exception as exc:
                    if not isinstance(exc, ConversionError):
                        logging.getLogger(__name__).exception(
                            "Indexing failed for document %s", d
                        )
                    msg = (
                        str(exc)
                        if isinstance(exc, ConversionError)
                        else "Conversion or indexing provider failed."
                    )
                    db.execute(
                        "UPDATE docs SET status='failed',error=? WHERE id=?", (msg, d)
                    )
                    index.remove(w, d)
                    path.unlink(missing_ok=True)
                results.append(
                    doc_info(
                        db.execute(
                            "SELECT * FROM docs WHERE w=? AND id=?", (w, d)
                        ).fetchone()
                    )
                )
            for result in results:
                if result["status"] == "indexed":
                    chat = await create_thread(
                        w, Thread(title=result["filename"][:200])
                    )
                    result["thread_id"] = chat["thread_id"]
        return results

    @router.delete("/documents/{document_id}")
    async def delete(workspace_id: str, document_id: str):
        async with locks[workspace_id]:
            if not db.execute(
                "UPDATE docs SET status='deleted',chunks='[]' WHERE w=? AND id=? AND status!='deleted'",
                (workspace_id, document_id),
            ).rowcount:
                raise HTTPException(404, "Unknown document")
            index.remove(workspace_id, document_id)
            (s.data_dir / (document_id + ".pdf")).unlink(missing_ok=True)
        return {"status": "deleted"}

    @router.post("/threads", status_code=201)
    async def create_thread(workspace_id: str, body: Thread = Thread()):
        workspace(workspace_id)
        t, timestamp = str(uuid4()), now()
        db.execute(
            "INSERT INTO threads VALUES(?,?,?,?,?)",
            (t, workspace_id, body.title, timestamp, timestamp),
        )
        return dict(
            thread_id=t,
            workspace_id=workspace_id,
            title=body.title,
            created_at=timestamp,
            updated_at=timestamp,
        )

    @router.get("/threads")
    async def threads(workspace_id: str):
        workspace(workspace_id)
        return [
            dict(r)
            for r in db.execute(
                "SELECT id AS thread_id,w AS workspace_id,title,created_at,updated_at "
                "FROM threads WHERE w=? ORDER BY updated_at DESC",
                (workspace_id,),
            )
        ]

    def transcript(t):
        entries = []
        for r in db.execute("SELECT * FROM turns WHERE t=? ORDER BY seq", (t,)):
            entries.extend(
                [
                    dict(
                        role="user",
                        content=json.loads(r["request"])["question"],
                        client_message_id=r["mid"],
                    ),
                    dict(role="assistant", **json.loads(r["result"])),
                ]
            )
        return entries

    @router.get("/threads/{thread_id}/messages")
    async def messages(workspace_id: str, thread_id: str):
        thread(workspace_id, thread_id)
        return transcript(thread_id)

    @router.post("/threads/{thread_id}/messages")
    async def post(workspace_id: str, thread_id: str, body: Message):
        w, t = workspace_id, thread_id
        thread(w, t)
        async with locks[t], locks[w]:
            raw = body.model_dump_json()
            prior = db.execute(
                "SELECT request,result FROM turns WHERE t=? AND mid=?",
                (t, body.client_message_id),
            ).fetchone()
            if prior:
                if prior["request"] != raw:
                    raise HTTPException(
                        409, "Message ID already used with different input"
                    )
                return json.loads(prior["result"])
            active = [
                r[0]
                for r in db.execute(
                    "SELECT id FROM docs WHERE w=? AND status='indexed'", (w,)
                )
            ]
            docs = active if body.document_ids is None else body.document_ids
            if set(docs) - set(active):
                raise HTTPException(404, "Unknown or inactive document")
            config = {"configurable": {"thread_id": t}}
            try:
                snapshot = await graph.aget_state(config)
                saved = snapshot.values.get("messages", [])
                turns = db.execute(
                    "SELECT mid FROM turns WHERE t=? ORDER BY seq", (t,)
                ).fetchall()
                expected_ids = [
                    role + ":" + row["mid"]
                    for row in turns
                    for role in ("user", "assistant")
                ]
                updates = []
                if [getattr(msg, "id", None) for msg in saved] != expected_ids:
                    # Repair legacy or interrupted checkpoints from the committed transcript.
                    updates.append(RemoveMessage(id=REMOVE_ALL_MESSAGES))
                    for row in db.execute(
                        "SELECT mid,request,result FROM turns WHERE t=? ORDER BY seq",
                        (t,),
                    ):
                        updates.extend(
                            [
                                HumanMessage(
                                    id="user:" + row["mid"],
                                    content=json.loads(row["request"])["question"],
                                ),
                                AIMessage(
                                    id="assistant:" + row["mid"],
                                    content=json.loads(row["result"])["answer"],
                                ),
                            ]
                        )
                updates.append(
                    HumanMessage(
                        id="user:" + body.client_message_id, content=body.question
                    )
                )
                state = await graph.ainvoke(
                    dict(
                        workspace=w,
                        documents=docs,
                        messages=updates,
                        message_id=body.client_message_id,
                        question=body.question,
                        allow_web=body.allow_web,
                    ),
                    config,
                )
            except Exception as exc:
                logging.getLogger(__name__).exception("Question failed")
                raise HTTPException(502, "Retrieval or model provider failed") from exc
            result = dict(state["result"], thread_id=t)
            if not body.debug:
                result.pop("debug")
            timestamp = now()
            db.execute("BEGIN")
            try:
                db.execute(
                    "INSERT INTO turns(t,mid,request,result,created_at) VALUES(?,?,?,?,?)",
                    (t, body.client_message_id, raw, json.dumps(result), timestamp),
                )
                db.execute(
                    "UPDATE threads SET updated_at=? WHERE id=? AND w=?",
                    (timestamp, t, w),
                )
                db.commit()
            except Exception:
                db.rollback()
                raise
            return result

    @router.post("/threads/{thread_id}/messages/stream")
    async def stream_message(workspace_id: str, thread_id: str, body: Message):
        thread(workspace_id, thread_id)

        async def events():
            queue = asyncio.Queue()

            async def run():
                token = sink.set(queue.put_nowait)
                try:
                    result = await post(workspace_id, thread_id, body)
                    queue.put_nowait({"type": "complete", "value": result})
                except HTTPException as exc:
                    queue.put_nowait({"type": "error", "value": exc.detail})
                except Exception:
                    queue.put_nowait(
                        {"type": "error", "value": "Unable to finish the turn."}
                    )
                finally:
                    sink.reset(token)

            task = asyncio.create_task(run())
            try:
                while True:
                    event = await queue.get()
                    yield json.dumps(event) + "\n"
                    if event["type"] in ("complete", "error"):
                        break
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        return StreamingResponse(
            events(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @router.post("/questions")
    async def question(workspace_id: str, body: Question):
        t = await create_thread(workspace_id, Thread(title=body.question[:200]))
        return await post(
            workspace_id,
            t["thread_id"],
            Message(**body.model_dump(), client_message_id=str(uuid4())),
        )

    api.include_router(router)
    assets = Path(__file__).resolve().parents[1] / "frontend" / "dist"
    if assets.is_dir():
        from fastapi.staticfiles import StaticFiles

        api.mount("/", StaticFiles(directory=assets, html=True), name="frontend")
    return api


app = create_app()
