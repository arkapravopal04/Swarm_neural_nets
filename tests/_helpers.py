"""Shared lightweight test stubs and helpers across tests/test_phase*.py."""
import os
import pickle
import sys
import types
from types import SimpleNamespace

import numpy as np
import torch


class NullMemoryStore:
    def write(self, record_type, text, metadata):
        return 1

    def get_success_cache(self, description, task_id=None):
        return None

    def query(self, *args, **kwargs):
        return []

    def query_ghosts(self, *args, **kwargs):
        return []

    def save_ghosts(self):
        return None


class FakeInputs(dict):
    def to(self, device):
        return self

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


class FakeChatTok:
    eos_token_id = 151645
    pad_token_id = 151645
    unk_token_id = 0
    vocab_size = 152000
    chat_template = (
        "{% for m in messages %}<|im_start|>{{ m.role }}\n"
        "{% if m.role == 'assistant' %}<think>\n\n</think>\n\n{% endif %}"
        "{{ m.content }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n"
        "{% if not enable_thinking %}<think>\n\n</think>\n\n{% endif %}{% endif %}"
    )

    def __init__(self):
        self._toks = {
            "<|im_start|>": 151644,
            "<|im_end|>": 151645,
            "<|endoftext|>": 151643,
            "\n": 198,
        }
        self._rev = {}

    def convert_tokens_to_ids(self, tok):
        return self._toks.get(tok, 0)

    def _encode_str(self, s):
        ids = []
        i = 0
        specials = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
        while i < len(s):
            hit = next((sp for sp in specials if s.startswith(sp, i)), None)
            if hit is not None:
                ids.append(self._toks[hit])
                i += len(hit)
            else:
                ch = s[i]
                tid = 1000 + ord(ch)
                self._rev[tid] = ch
                ids.append(tid)
                i += 1
        return ids

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False,
                            enable_thinking=False, return_tensors=None, **_):
        parts = []
        for m in messages:
            if m["role"] == "user":
                parts.append(f"<|im_start|>user\n{m['content']}<|im_end|>\n")
            elif m["role"] == "assistant":
                parts.append(f"<|im_start|>assistant\n<think>\n\n</think>\n\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            tail = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
            parts.append(f"<|im_start|>assistant\n{tail}")
        rendered = "".join(parts)
        if not tokenize:
            return rendered
        ids = self._encode_str(rendered)
        return torch.tensor([ids], dtype=torch.long) if return_tensors == "pt" else ids

    def __call__(self, text, return_tensors=None, add_special_tokens=True, **_):
        ids = self._encode_str(text)
        if return_tensors == "pt":
            return FakeInputs(input_ids=torch.tensor([ids], dtype=torch.long))
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=False):
        if torch.is_tensor(ids):
            ids = ids.tolist()
        out = []
        specials_map = {151644: "<|im_start|>", 151645: "<|im_end|>", 151643: "<|endoftext|>"}
        for tid in ids:
            if tid in specials_map:
                if not skip_special_tokens:
                    out.append(specials_map[tid])
            elif tid == 198:
                out.append("\n")
            else:
                out.append(self._rev.get(tid, "?"))
        return "".join(out)


def fake_faiss_module():
    class _FakeFlatIP:
        def __init__(self, d):
            self.d = d

    class _FakeIndexIDMap:
        def __init__(self, base_or_d=None):
            self.d = base_or_d if isinstance(base_or_d, int) else getattr(base_or_d, "d", 4)
            self._vecs = []
            self._ids = []

        @property
        def ntotal(self):
            return len(self._ids)

        @property
        def id_map(self):
            return list(self._ids)

        def add_with_ids(self, vecs, ids):
            for v, idx in zip(vecs, ids):
                self._vecs.append(np.array(v, dtype=np.float32))
                self._ids.append(int(idx))

        def search(self, q, k):
            if k <= 0 or not self._vecs:
                return np.zeros((1, max(0, k)), dtype=np.float32), np.full((1, max(0, k)), -1, dtype=np.int64)
            mat = np.stack(self._vecs)
            sims = mat @ q[0]
            order = np.argsort(-sims)[:k]
            scores = np.array([[float(sims[i]) for i in order]], dtype=np.float32)
            ids = np.array([[self._ids[i] for i in order]], dtype=np.int64)
            return scores, ids

    fake_faiss = types.ModuleType("faiss")
    fake_faiss.IndexFlatIP = _FakeFlatIP
    fake_faiss.IndexIDMap = _FakeIndexIDMap
    fake_faiss.vector_to_array = lambda x: np.asarray(x, dtype=np.int64)
    fake_faiss.write_index = lambda idx, path: open(path, "wb").write(
        pickle.dumps({"d": idx.d, "vecs": idx._vecs, "ids": idx._ids})
    )

    def _read_index(path):
        data = pickle.loads(open(path, "rb").read())
        idx = _FakeIndexIDMap(data["d"])
        idx._vecs = data["vecs"]
        idx._ids = data["ids"]
        return idx

    fake_faiss.read_index = _read_index
    return fake_faiss


def install_fake_ml_modules(monkeypatch, env_log=None):
    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float16 = "float16"
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _TransformersSpy(types.ModuleType):
        def __getattr__(self, name):
            if env_log is not None:
                env_log.append(
                    (os.environ.get("HF_HUB_DISABLE_XET"),
                     os.environ.get("HUGGINGFACE_HUB_DISABLE_UPDATE_CHECK"))
                )
            return object

    monkeypatch.setitem(sys.modules, "transformers", _TransformersSpy("transformers"))

    fake_st = types.ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = object
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    fake_peft = types.ModuleType("peft")
    fake_peft.PeftModel = object
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    if "faiss" not in sys.modules:
        try:
            import faiss  # noqa: F401
        except ImportError:
            monkeypatch.setitem(sys.modules, "faiss", fake_faiss_module())
