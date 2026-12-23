"""
memory_store.py

Persistent vector memory for Project Hive.

Two independent FAISS indices:
    - ghost_index   : failure records. Persists across sessions (written to disk).
    - success_index : completed-subtask cache. Lives only for the current session
                      (never touches disk, wiped on clear_session()).
"""

import os
import json
import time
import threading
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import faiss


EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

SUCCESS_CACHE_THRESHOLD = 0.45
# An accepted entry written by a DIFFERENT task must clear this instead.
# None = never served. Serving one completes this task with another task's
# answer, unjudged, and no similarity score makes that safe: "record X" vs
# "record Y" scores 0.92 and "minimise the variance" vs "minimise the return"
# 0.99, so 0.85 closed subtasks with a sibling's answer (g6 T3-11, T3-06).
# Same-task entries keep SUCCESS_CACHE_THRESHOLD: their description is the
# query itself.
CROSS_TASK_SUCCESS_CACHE_THRESHOLD: Optional[float] = None

# Judging outcome recorded on every success-cache entry. Only ACCEPTED is
# servable; anything else -- including an entry with no outcome at all --
# is stored and counted but never served.
OUTCOME_ACCEPTED = "accepted"


@dataclass
class SuccessLookup:
    hit: Optional[dict] = None      # an ACCEPTED entry, or None (a miss)
    hit_score: float = 0.0
    negative_count: int = 0         # non-servable entries at/above threshold
    negative_outcomes: dict = field(default_factory=dict)  # outcome -> count
    cross_task_below_threshold: int = 0  # accepted, other task, under the cross-task bar
    cross_task_blocked: list = field(default_factory=list)  # (score, donor_task_id)


class MemoryStore:
    def __init__(self, ghost_persist_path=None, embedding_dim=EMBEDDING_DIM, embed_model=None):
        self.embedding_dim = embedding_dim
        self._lock = threading.Lock()
        if embed_model is None:
            from sentence_transformers import SentenceTransformer
            embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self._embedder = embed_model

        self.ghost_persist_path = ghost_persist_path
        self.ghost_index = None
        self.ghost_metadata = {}
        self._ghost_next_id = 0

        self.success_index = faiss.IndexIDMap(faiss.IndexFlatIP(embedding_dim))
        self.success_metadata = {}
        self._success_next_id = 0

        self._load_ghosts()

    def _embed(self, text: str) -> np.ndarray:
        raw = self._embedder.encode(text, normalize_embeddings=True)
        vec = np.asarray(raw, dtype="float32").ravel()
        if vec.shape != (self.embedding_dim,):
            raise ValueError(
                f"Expected embedding dim {self.embedding_dim}, got shape {vec.shape}"
            )
        norm = float(np.linalg.norm(vec))
        if not (np.all(np.isfinite(vec)) and np.isfinite(norm)) or norm <= 0.0:
            raise ValueError(f"Non-finite or zero-norm embedding vector for text {text[:60]!r}")
        return (vec / norm).reshape(1, -1)

    def write(self, record_type: str, text: str, metadata: dict) -> int:
        if record_type not in ("ghost", "success"):
            raise ValueError(f"Unknown record_type: {record_type!r}")

        vec = self._embed(text)
        entry = {
            **metadata,
            "task_description": text,
            "timestamp": time.time(),
        }
        if record_type == "ghost":
            json.dumps(entry, ensure_ascii=False)

        with self._lock:
            if record_type == "ghost":
                if self.ghost_index is None:
                    self.ghost_index = faiss.IndexIDMap(faiss.IndexFlatIP(self.embedding_dim))
                record_id = self._ghost_next_id
                self._ghost_next_id += 1
                self.ghost_index.add_with_ids(vec, np.array([record_id], dtype="int64"))
                self.ghost_metadata[record_id] = entry
                self._save_ghosts_unlocked()
            else:
                record_id = self._success_next_id
                self._success_next_id += 1
                self.success_index.add_with_ids(vec, np.array([record_id], dtype="int64"))
                self.success_metadata[record_id] = entry

        return record_id

    def query(self, text: str, record_type: str, top_k: Optional[int] = 5) -> list:
        if record_type not in ("ghost", "success"):
            raise ValueError(f"Unknown record_type: {record_type!r}")

        vec = self._embed(text)
        with self._lock:
            index = self.ghost_index if record_type == "ghost" else self.success_index
            metadata_store = self.ghost_metadata if record_type == "ghost" else self.success_metadata

            if index is None or index.ntotal == 0:
                return []

            k = index.ntotal if top_k is None else min(int(top_k), index.ntotal)
            if k <= 0:
                return []
            scores, ids = index.search(vec, k)

            results = []
            for score, rid in zip(scores[0], ids[0]):
                if rid == -1:
                    continue
                results.append({
                    "id": int(rid),
                    "score": float(score),
                    "metadata": dict(metadata_store.get(int(rid), {})),
                })
            return results

    def get_success_cache(self, task_description: str,
                          threshold: float = SUCCESS_CACHE_THRESHOLD,
                          task_id: Optional[str] = None,
                          cross_task_threshold: Optional[float] = CROSS_TASK_SUCCESS_CACHE_THRESHOLD,
                          ) -> SuccessLookup:
        """Query the session success index atomically for matches at or above threshold."""
        # Every neighbour at/above the threshold is read, not just the top
        # one: a task's own failure scores ~1.0 against itself and would
        # otherwise shadow an accepted entry behind it. Same embedding, same
        # score, same threshold -- only how many neighbours are read.
        # An accepted entry from another task, or for an unnamed one, is only
        # servable at/above cross_task_threshold, and never when that is None
        # (see its constant).
        lookup = SuccessLookup()
        for h in self.query(task_description, "success", top_k=None):
            score = h["score"]
            if not np.isfinite(score):
                continue
            if score < threshold:
                break
            meta = h["metadata"]
            if meta.get("outcome") == OUTCOME_ACCEPTED:
                # No task_id: the donor cannot be shown to be the same task.
                cross_task = task_id is None or meta.get("task_id") != task_id
                if cross_task and (cross_task_threshold is None or score < cross_task_threshold):
                    lookup.cross_task_below_threshold += 1
                    lookup.cross_task_blocked.append((round(score, 3), meta.get("task_id")))
                    continue
                if lookup.hit is None:
                    lookup.hit, lookup.hit_score = meta, score
            else:
                outcome = meta.get("outcome") or "unknown"
                lookup.negative_count += 1
                lookup.negative_outcomes[outcome] = lookup.negative_outcomes.get(outcome, 0) + 1
        return lookup

    def query_ghosts(self, task_description: str, top_k: int = 3) -> list:
        return self.query(task_description, "ghost", top_k=top_k)

    def clear_session(self):
        with self._lock:
            self.success_index = faiss.IndexIDMap(faiss.IndexFlatIP(self.embedding_dim))
            self.success_metadata = {}
            self._success_next_id = 0

    def _save_ghosts_unlocked(self):
        """Persist ghost_index + ghost_metadata to disk. Caller must hold self._lock.

        FIX: confirmed via a real crash -- this previously wrote both files
        directly (`open(path, "w")` / `faiss.write_index(path)`), with no
        atomicity at all. Ghosts are saved on every single write() call, so
        any interruption during a save (Kaggle kernel timeout, OOM kill, or
        manual stop -- all common during a colony run that's actively
        spiraling through repeated agent deaths) can leave a truncated,
        half-written JSON file on disk. Confirmed exactly this: a
        subsequent run's __init__ -> _load_ghosts() -> json.load() crashed
        immediately with "JSONDecodeError: Expecting value" at a mid-object
        byte offset, taking down colony construction for a COMPLETELY
        unrelated later problem before a single tick ever ran.

        Now writes to a temporary path first, then atomically renames over
        the real path with os.replace() -- which on both POSIX and Windows
        either fully succeeds or leaves the original file completely
        untouched. There is no window where a reader can observe a
        partially-written file at the real path.
        """
        if not self.ghost_persist_path:
            return
        os.makedirs(os.path.dirname(self.ghost_persist_path) or ".", exist_ok=True)

        faiss_path = self.ghost_persist_path + ".faiss"
        json_path = self.ghost_persist_path + ".json"

        json_str = json.dumps({
            "next_id": self._ghost_next_id,
            "metadata": self.ghost_metadata,
        }, ensure_ascii=False)

        tmp_json_path = json_path + ".tmp"
        tmp_faiss_path = faiss_path + ".tmp"
        try:
            with open(tmp_json_path, "w", encoding="utf-8") as f:
                f.write(json_str)

            if self.ghost_index is not None:
                faiss.write_index(self.ghost_index, tmp_faiss_path)
                os.replace(tmp_faiss_path, faiss_path)

            os.replace(tmp_json_path, json_path)
        except Exception:
            for p in (tmp_json_path, tmp_faiss_path):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
            raise

    def save_ghosts(self):
        with self._lock:
            self._save_ghosts_unlocked()

    def _load_ghosts(self):
        """Load ghost_index + ghost_metadata from disk if they exist.

        FIX: confirmed via a real crash -- this previously had zero error
        handling around faiss.read_index()/json.load(). A ghost file
        corrupted by a prior interrupted write crashed MemoryStore.__init__()
        outright, which crashed build_orchestrator() before a single tick of
        a totally unrelated future run ever executed. A corrupted ghost
        file is lost history, not a reason to refuse to start -- degrade to
        an empty ghost index and let the run proceed. Combined with the
        atomic-write fix above, this should only ever trigger on a file
        corrupted before this fix was deployed.
        """
        if not self.ghost_persist_path:
            return
        faiss_path = self.ghost_persist_path + ".faiss"
        json_path = self.ghost_persist_path + ".json"
        if os.path.exists(faiss_path) and os.path.exists(json_path):
            try:
                loaded_index = faiss.read_index(faiss_path)
                if loaded_index.d != self.embedding_dim:
                    raise ValueError(
                        f"ghost FAISS dim {loaded_index.d} != expected {self.embedding_dim}"
                    )
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                loaded_metadata = {int(k): v for k, v in data["metadata"].items()}
                loaded_next_id = int(data["next_id"])
            except Exception as e:
                print(
                    f"Warning: ghost persistence at {self.ghost_persist_path!r} is "
                    f"corrupted or unreadable ({e!r}) -- starting with an empty "
                    f"ghost index instead of crashing colony construction. The "
                    f"corrupted file(s) will be overwritten on the next ghost write."
                )
                return
            max_meta_id = max(loaded_metadata.keys(), default=-1)
            max_faiss_id = -1
            try:
                id_map = getattr(loaded_index, "id_map", None)
                if id_map is not None:
                    arr = faiss.vector_to_array(id_map)
                    if len(arr) > 0:
                        max_faiss_id = int(np.max(arr))
            except Exception:
                pass
            self.ghost_index = loaded_index
            self.ghost_metadata = loaded_metadata
            self._ghost_next_id = max(loaded_next_id, max_meta_id + 1, max_faiss_id + 1)