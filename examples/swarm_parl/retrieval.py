# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Multi-corpus retrieval & document-open HTTP server (Wiki-18 + BrowseComp-Plus)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
import json
import mmap
from pathlib import Path
import threading
from typing import Any

import numpy as np

from examples.swarm_r2orch import paper_retrieval


class LocalDenseCorpusRetriever:
  """Exact inner-product dense retriever + O(1) mmap `open_doc` for ~100K corpora."""

  def __init__(
      self,
      corpus_dir: str | Path,
      query_encoder: Any,
  ) -> None:
    root = Path(corpus_dir)
    self._encode_queries = query_encoder
    self.offsets = np.load(root / "corpus.offsets.npy")
    self.total = int(self.offsets.shape[0])
    self._corpus_file = (root / "corpus.jsonl").open("rb")
    self.corpus = mmap.mmap(
        self._corpus_file.fileno(), 0, access=mmap.ACCESS_READ
    )
    docid_map_path = root / "docid_to_idx.json"
    self.docid_to_idx: dict[str, int] = (
        json.loads(docid_map_path.read_text(encoding="utf-8"))
        if docid_map_path.is_file()
        else {}
    )
    vec_path = root / "vectors_fp16.npy"
    if not vec_path.is_file():
      raise FileNotFoundError(f"Missing dense index vectors: {vec_path}")
    self.vectors_f32 = np.asarray(np.load(vec_path), dtype=np.float32)
    self._lock = threading.Lock()

  def _read_doc_at(self, idx: int) -> dict[str, Any]:
    if idx < 0 or idx >= self.total:
      return {}
    start = int(self.offsets[idx])
    end = (
        int(self.offsets[idx + 1])
        if idx + 1 < self.total
        else self.corpus.size()
    )
    raw = self.corpus[start:end].decode("utf-8", errors="replace").strip()
    return json.loads(raw) if raw else {}

  @staticmethod
  def _lexical_overlap(query: str, text: str) -> float:
    q_terms = {t for t in query.lower().split() if len(t) > 2}
    if not q_terms:
      return 0.0
    low = text.lower()
    hits = sum(1 for t in q_terms if t in low)
    return hits / len(q_terms)

  def search(
      self,
      texts: list[str],
      topk: int = 5,
      *,
      hybrid_rerank: bool = True,
  ) -> list[list[dict[str, Any]]]:
    with self._lock:
      q_vecs = self._encode_queries(texts)[: len(texts)]
    scores = q_vecs @ self.vectors_f32.T
    k = max(1, min(int(topk), self.total))
    pool_k = min(self.total, max(k * 8, 40)) if hybrid_rerank else k
    out: list[list[dict[str, Any]]] = []
    for query, row in zip(texts, scores):
      part = np.argpartition(-row, pool_k - 1)[:pool_k]
      order = part[np.argsort(-row[part], kind="stable")]
      scored: list[tuple[float, dict[str, Any], float]] = []
      for rank_i, idx in enumerate(order):
        doc = self._read_doc_at(int(idx))
        doc.setdefault("docid", str(int(idx)))
        dense_s = float(row[int(idx)])
        if hybrid_rerank:
          txt = f"{doc.get('title', '')} {doc.get('contents', doc.get('text', ''))[:4000]}"
          lex = self._lexical_overlap(query, txt)
          rrf = 1.0 / (60.0 + rank_i + 1.0) + 0.025 * lex
        else:
          rrf = dense_s
        scored.append((rrf, doc, dense_s))
      scored.sort(key=lambda item: item[0], reverse=True)
      out.append(
          [{"document": doc, "score": ds} for _, doc, ds in scored[:k]]
      )
    return out

  def _resolve_doc(self, docid: str) -> tuple[str, dict[str, Any] | None]:
    key = str(docid or "").strip()
    idx = self.docid_to_idx.get(key)
    if idx is None and key.isdigit():
      idx = int(key)
    if idx is None:
      return key, None
    doc = self._read_doc_at(idx)
    return key, (doc if doc else None)

  def open_doc(
      self, docid: str, *, offset: int = 0, max_chars: int = 3000
  ) -> dict[str, Any]:
    key, doc = self._resolve_doc(docid)
    if doc is None:
      return {
          "found": False,
          "docid": key,
          "title": "",
          "url": "",
          "contents": "",
          "total_chars": 0,
      }
    full = str(doc.get("contents", doc.get("text", "")))
    start = max(0, min(int(offset), len(full)))
    return {
        "found": True,
        "docid": str(doc.get("docid", key)),
        "title": str(doc.get("title", "")),
        "url": str(doc.get("url", "")),
        "offset": start,
        "total_chars": len(full),
        "contents": full[start : start + int(max_chars)],
    }

  def find_in_doc(
      self,
      docid: str,
      query: str,
      *,
      max_matches: int = 5,
      window: int = 320,
  ) -> dict[str, Any]:
    """Finds keyword-matching windows anywhere inside a long document."""
    key, doc = self._resolve_doc(docid)
    if doc is None:
      return {"found": False, "docid": key, "matches": []}
    full = str(doc.get("contents", doc.get("text", "")))
    low = full.lower()
    terms = [t for t in str(query or "").lower().split() if len(t) > 1]
    if not terms:
      return {"found": True, "docid": key, "matches": [full[: window * 2]]}
    spans: list[tuple[int, str]] = []
    seen_pos: list[int] = []
    for term in terms:
      pos = 0
      while len(spans) < max_matches * 3:
        hit = low.find(term, pos)
        if hit < 0:
          break
        if all(abs(hit - p) > window for p in seen_pos):
          seen_pos.append(hit)
          s = max(0, hit - window // 2)
          e = min(len(full), hit + window)
          spans.append((s, full[s:e]))
        pos = hit + len(term)
    spans.sort(key=lambda x: x[0])
    return {
        "found": True,
        "docid": str(doc.get("docid", key)),
        "title": str(doc.get("title", "")),
        "total_chars": len(full),
        "matches": [f"[char {s}] {snip}" for s, snip in spans[:max_matches]],
    }


class _MultiCorpusHandler(BaseHTTPRequestHandler):
  wiki_retriever: Any = None
  browsecomp_retriever: LocalDenseCorpusRetriever | None = None
  search_lock: threading.Lock = threading.Lock()

  def log_message(self, fmt: str, *args: Any) -> None:
    del fmt, args

  def _send_json(self, code: int, payload: dict[str, Any]) -> None:
    body = json.dumps(payload).encode("utf-8")
    self.send_response(code)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)

  def do_GET(self) -> None:  # pylint: disable=invalid-name
    if self.path != "/health":
      self._send_json(404, {"error": "not found"})
      return
    bc = self.browsecomp_retriever
    self._send_json(
        200,
        {
            "status": "ok",
            "wiki18": getattr(self.wiki_retriever, "total", 0),
            "browsecomp": bc.total if bc is not None else 0,
        },
    )

  def _handle_retrieve(self, req: dict[str, Any]) -> None:
    queries = [str(q) for q in (req.get("queries") or [])]
    topk = int(req.get("topk", 3))
    corpus = str(req.get("corpus", "wiki18")).strip().lower()
    bc = self.browsecomp_retriever
    with self.search_lock:
      if corpus == "browsecomp" and bc is not None:
        res = bc.search(queries, topk=topk)
      else:
        res = self.wiki_retriever.search(queries, topk=topk)
    self._send_json(200, {"result": res})

  def _handle_open_doc(self, req: dict[str, Any]) -> None:
    bc = self.browsecomp_retriever
    if bc is None:
      self._send_json(404, {"error": "browsecomp corpus not loaded"})
      return
    doc = bc.open_doc(
        str(req.get("docid", "")),
        offset=int(req.get("offset", 0)),
        max_chars=int(req.get("max_chars", 3000)),
    )
    self._send_json(200, doc)

  def _handle_find_in_doc(self, req: dict[str, Any]) -> None:
    bc = self.browsecomp_retriever
    if bc is None:
      self._send_json(404, {"error": "browsecomp corpus not loaded"})
      return
    res = bc.find_in_doc(
        str(req.get("docid", "")),
        str(req.get("query", "")),
        max_matches=int(req.get("max_matches", 5)),
    )
    self._send_json(200, res)

  def do_POST(self) -> None:  # pylint: disable=invalid-name
    length = int(self.headers.get("Content-Length", "0"))
    req = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
    if self.path == "/retrieve":
      self._handle_retrieve(req)
    elif self.path == "/open_doc":
      self._handle_open_doc(req)
    elif self.path == "/find_in_doc":
      self._handle_find_in_doc(req)
    else:
      self._send_json(404, {"error": "not found"})


def start_multi_corpus_retrieval_server(
    wiki18_dir: str | Path,
    e5_model_dir: str | Path,
    *,
    browsecomp_dir: str | Path | None = None,
    port: int = 18610,
    tpu_devices: list[Any] | None = None,
) -> tuple[ThreadingHTTPServer, Any, LocalDenseCorpusRetriever | None]:
  """Starts a unified HTTP server backing both Wiki-18 and BrowseComp-Plus."""
  wiki_ret = paper_retrieval.TpuWiki18Retriever(
      wiki18_dir, e5_model_dir, tpu_devices=tpu_devices
  )
  wiki_ret.warm_up()
  bc_ret: LocalDenseCorpusRetriever | None = None
  if browsecomp_dir is not None and (Path(browsecomp_dir) / "vectors_fp16.npy").is_file():
    bc_ret = LocalDenseCorpusRetriever(browsecomp_dir, wiki_ret.encode_queries)
  handler_cls = type(
      "_BoundMultiCorpusHandler",
      (_MultiCorpusHandler,),
      {
          "wiki_retriever": wiki_ret,
          "browsecomp_retriever": bc_ret,
          "search_lock": threading.Lock(),
      },
  )
  server = ThreadingHTTPServer(("127.0.0.1", port), handler_cls)
  thread = threading.Thread(target=server.serve_forever, daemon=True)
  thread.start()
  return server, wiki_ret, bc_ret
