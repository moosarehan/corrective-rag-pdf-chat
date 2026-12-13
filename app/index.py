import hashlib
import re
from collections import Counter
from functools import cached_property
from uuid import UUID, uuid5

from pypdf import PdfReader
from qdrant_client import QdrantClient, models as m


class ConversionError(ValueError):
    pass


class Reader:
    def __init__(self, settings):
        self.s = settings

    @cached_property
    def converter(self):
        from docling.document_converter import DocumentConverter, PdfFormatOption
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            PdfPipelineOptions,
            RapidOcrOptions,
        )

        options = PdfPipelineOptions(
            do_ocr=True,
            do_table_structure=True,
            ocr_options=RapidOcrOptions(backend="onnxruntime"),
        )
        return DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
        )

    @cached_property
    def chunker(self):
        from docling.chunking import HybridChunker
        from docling_core.transforms.chunker.tokenizer.huggingface import (
            HuggingFaceTokenizer,
        )
        from transformers import AutoTokenizer

        tokenizer = HuggingFaceTokenizer(
            tokenizer=AutoTokenizer.from_pretrained(self.s.tokenizer),
            max_tokens=self.s.token_budget,
        )
        return HybridChunker(tokenizer=tokenizer)

    def read(self, path):
        validate_pdf(path)
        doc = self.converter.convert(path).document
        rows = []
        covered = set()
        for chunk in self.chunker.chunk(dl_doc=doc):
            if not chunk.text.strip():
                continue
            pages = set()
            spans = []
            for item in chunk.meta.doc_items:
                source = item.get_ref().resolve(doc)
                for prov in source.prov:
                    pages.add(prov.page_no)
                    text = getattr(source, "text", "")
                    a, b = prov.charspan
                    fragment = text[a:b]
                    if fragment.strip():
                        spans.append([fragment, prov.page_no])
            covered.update(pages)
            rows.append(
                dict(
                    text=chunk.text.replace("\x00", ""),
                    context=self.chunker.contextualize(chunk),
                    heading_path=chunk.meta.headings or [],
                    page_numbers=sorted(pages),
                    spans=spans,
                )
            )
        if not rows:
            raise ConversionError("No usable text after OCR.")
        return rows, sorted(set(doc.pages) - covered)


def validate_pdf(path):
    try:
        pdf = PdfReader(path)
        if pdf.is_encrypted:
            raise ConversionError("Encrypted PDF.")
        if not len(pdf.pages):
            raise ConversionError("PDF contains no pages.")
    except ConversionError:
        raise
    except Exception as exc:
        raise ConversionError("Invalid or corrupt PDF.") from exc


class Index:
    name = "pdf_chunks"

    def __init__(self, s):
        self.s = s
        self.client = QdrantClient(path=str(s.data_dir / "qdrant"))
        if not self.client.collection_exists(self.name):
            self.client.create_collection(
                self.name,
                vectors_config={
                    "dense": m.VectorParams(
                        size=s.dimensions, distance=m.Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    "bm25": m.SparseVectorParams(modifier=m.Modifier.IDF)
                },
            )

    def sparse(self, text, query=False):
        tokens = re.findall(r"\w+", text.casefold())
        counts = Counter(
            int.from_bytes(hashlib.blake2s(t.encode(), digest_size=4).digest(), "big")
            for t in tokens
        )
        norm = self.s.bm25_k1 * (
            1 - self.s.bm25_b + self.s.bm25_b * len(tokens) / self.s.bm25_avg_length
        )
        return m.SparseVector(
            indices=list(counts),
            values=[
                1.0 if query else n * (self.s.bm25_k1 + 1) / (n + norm)
                for n in counts.values()
            ],
        )

    async def add(self, rows, workspace, doc, filename, provider):
        for start in range(0, len(rows), 32):
            batch = rows[start : start + 32]
            vectors = await provider.embed([r["context"] for r in batch])
            points = []
            for offset, (row, vector) in enumerate(zip(batch, vectors, strict=True)):
                cid = str(uuid5(UUID(doc), str(start + offset)))
                row.update(
                    workspace_id=workspace,
                    document_id=doc,
                    filename=filename,
                    chunk_id=cid,
                )
                points.append(
                    m.PointStruct(
                        id=cid,
                        payload=row,
                        vector={"dense": vector, "bm25": self.sparse(row["context"])},
                    )
                )
            self.client.upsert(self.name, points, wait=True)

    def scope(self, workspace, docs):
        return m.Filter(
            must=[
                m.FieldCondition(
                    key="workspace_id", match=m.MatchValue(value=workspace)
                ),
                m.FieldCondition(key="document_id", match=m.MatchAny(any=docs)),
            ]
        )

    def remove(self, workspace, doc):
        self.client.delete(self.name, self.scope(workspace, [doc]), wait=True)

    async def search(self, workspace, docs, question, provider):
        scope = self.scope(workspace, docs)
        embed_query = getattr(provider, "embed_query", provider.embed)
        (dense,) = await embed_query([question])
        prefetch = [
            m.Prefetch(query=v, using=name, filter=scope, limit=self.s.retrieval_k * 4)
            for name, v in [
                ("dense", dense),
                ("bm25", self.sparse(question, query=True)),
            ]
        ]
        hits = self.client.query_points(
            self.name,
            prefetch=prefetch,
            query=m.FusionQuery(fusion=m.Fusion.RRF),
            query_filter=scope,
            limit=self.s.retrieval_k,
            with_payload=True,
        )
        return [dict(hit.payload, rrf_score=hit.score) for hit in hits.points]
