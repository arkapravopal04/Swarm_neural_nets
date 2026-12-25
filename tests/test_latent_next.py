"""Comprehensive unit tests for LATENT_NEXT_PLAN (Track A, Track B OBF, Track C, & audit fixes)."""

import ast
import copy
import json
import os
import sys

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LATENT_DIR = os.path.join(ROOT, "latent")
for p in (ROOT, LATENT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import bench_obf  # noqa: E402
import bench_runner  # noqa: E402
import chain_test  # noqa: E402
import kv  # noqa: E402
import latent_bridge  # noqa: E402
import latent_data  # noqa: E402
import latent_pool  # noqa: E402
import run_track_c  # noqa: E402
import train_latent  # noqa: E402
import value_test  # noqa: E402


def _make_tiny_qwen3(seed: int = 0, hidden_size: int = 32, head_dim: int = 8, dtype=torch.float32):
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        max_position_embeddings=2048,
        initializer_range=0.1,
        tie_word_embeddings=True,
    )
    return Qwen3ForCausalLM._from_config(
        copy.deepcopy(cfg), attn_implementation="sdpa"
    ).to("cpu", dtype)


@pytest.fixture
def tiny_model():
    return _make_tiny_qwen3(seed=0).eval()


@pytest.fixture
def smoke_tok():
    return train_latent._SmokeTokenizer()


# ===========================================================================
# TRACK A: Feedback modes, LatentResProj, pure-answer loss, mixed precision,
#          grad diagnostics, exact-match checkpointing, & donor ablation
# ===========================================================================


@pytest.mark.parametrize("bottleneck", [None, 16])
def test_res_proj_near_zero_init_grad_and_roundtrip(tmp_path, bottleneck):
    torch.manual_seed(0)
    rp = kv.LatentResProj(hidden_size=32, bottleneck=bottleneck, init_scale=1e-3)
    x = torch.randn(1, 1, 32, requires_grad=True)
    delta = rp(x)
    assert delta.shape == x.shape
    assert float(delta.detach().norm()) < 0.05 * float(x.detach().norm())
    (x + delta).sum().backward()
    assert x.grad is not None and float(x.grad.norm()) > 0.0
    assert all(p.grad is not None and float(p.grad.norm()) > 0.0 for p in rp.parameters())

    kv.save_res_proj(rp, str(tmp_path))
    loaded = kv.load_res_proj(str(tmp_path))
    assert loaded is not None
    assert loaded.hidden_size == 32 and loaded.bottleneck == bottleneck
    with torch.no_grad():
        assert torch.allclose(rp(x.detach()), loaded(x.detach()), atol=1e-7)


def test_project_latent_grad_isolation_from_E(tiny_model):
    E = kv._embed_weight(tiny_model)
    E.requires_grad_(True)
    rp = kv.LatentResProj(hidden_size=32, init_scale=1e-3)

    for mode in ("raw", "rms_match", "res_proj"):
        E.grad = None
        h = torch.randn(1, 1, 32, requires_grad=True)
        e = kv.project_latent(h, E, mode=mode, res_proj=(rp if mode == "res_proj" else None))
        e.pow(2).sum().backward()
        assert h.grad is not None and float(h.grad.norm()) > 0.0
        assert E.grad is None, f"mode={mode} unexpectedly backpropped into E"


def test_think_latent_ablate_zero_shuffle_and_cross_item(tiny_model):
    ids1 = torch.randint(10, 200, (1, 16), dtype=torch.long)
    ids2 = torch.randint(10, 200, (1, 16), dtype=torch.long)
    mem1, _, _, h1 = kv.run_with_hidden(tiny_model, ids1, logits=None)
    mem2, _, _, h2 = kv.run_with_hidden(tiny_model, ids2, logits=None)
    rp = kv.LatentResProj(hidden_size=32, init_scale=1e-3)

    m_norm, st_norm, h_norm = kv.think_latent(
        tiny_model, mem1, h1, steps=4, mode="res_proj", res_proj=rp,
        capture_latents=True, return_last_h=True,
    )
    _, st_donor, _ = kv.think_latent(
        tiny_model, mem2, h2, steps=4, mode="res_proj", res_proj=rp,
        capture_latents=True, return_last_h=True,
    )
    m_cross, st_cross, h_cross = kv.think_latent(
        tiny_model, mem1, h1, steps=4, mode="res_proj", res_proj=rp,
        override_latents=st_donor["captured_latents"], return_last_h=True,
    )
    m_zero, st_zero, h_zero = kv.think_latent(
        tiny_model, mem1, h1, steps=4, mode="res_proj", res_proj=rp, ablate="zero", return_last_h=True
    )
    m_shuf, st_shuf, h_shuf = kv.think_latent(
        tiny_model, mem1, h1, steps=4, mode="res_proj", res_proj=rp, ablate="shuffle", ablate_seed=7, return_last_h=True
    )
    assert m_norm.slots == m_zero.slots == m_shuf.slots == m_cross.slots == mem1.slots + 4
    assert st_zero["e_norm_mean"] == 0.0
    assert st_cross["ablate"] == "cross_item" and st_cross["e_norm_mean"] > 0.0
    assert not torch.allclose(h_norm, h_zero, atol=1e-4)
    assert not torch.allclose(h_norm, h_shuf, atol=1e-4)
    assert not torch.allclose(h_norm, h_cross, atol=1e-4)


def test_tokenize_target_spans_pure_answer_and_bpe_merge():
    """Verify answer value is isolated from <|im_end|>/newline AND survives BPE space merge."""

    class _MockMergeTok:
        def convert_tokens_to_ids(self, tok_s):
            return 17 if tok_s == "<|im_end|>" else None

        def encode(self, text, add_special_tokens=False):
            tokens = []
            i = 0
            vocab = {
                "Step": 10,
                "\n": 11,
                "</think>": 12,
                "ANSWER": 13,
                ":": 14,
                " Yes": 15,
                " ": 16,
                "<|im_end|>": 17,
            }
            ordered = sorted(vocab.keys(), key=len, reverse=True)
            while i < len(text):
                for k in ordered:
                    if text.startswith(k, i):
                        tokens.append(vocab[k])
                        i += len(k)
                        break
                else:
                    tokens.append(20 + (ord(text[i]) % 50))
                    i += 1
            return tokens

    tok = _MockMergeTok()
    ex = {
        "target_reasoning": "Step",
        "target_format": "\n</think>\n\nANSWER: ",
        "target_answer_value": "Yes",
        "target_stop": "<|im_end|>",
        "target_trailing": "\n",
        "target_answer": "Yes<|im_end|>\n",
        "target": "Step\n</think>\n\nANSWER: Yes<|im_end|>\n",
    }
    t_ids, r_end, f_end, a_end, stop_end = train_latent._tokenize_target_spans(tok, ex)
    assert t_ids == tok.encode(ex["target"])
    assert t_ids[f_end:a_end] == [15]           # pure answer value (" Yes")
    assert t_ids[a_end:stop_end] == [17]        # stop token (<|im_end|>)
    assert t_ids[stop_end:] == [11]             # trailing \n masked -100


def test_pure_answer_loss_excludes_im_end_and_trailing_newline(smoke_tok):
    model = _make_tiny_qwen3(seed=2).eval()
    synth = latent_data.make_synthetic_examples(2)
    ex = dict(synth[0], answer="72")
    ex_final = latent_data.format_stage_example(
        ex, stage=4, c_latent=2, final_all_latent=True, fixed_n_latent=8
    )
    with torch.no_grad():
        l_mf, m_mf = train_latent.coconut_loss(
            model, smoke_tok, ex_final, latent_mode="rms_match", loss_mode="mask_format", return_metrics=True
        )
        l_ua, m_ua = train_latent.coconut_loss(
            model, smoke_tok, ex_final, latent_mode="rms_match", loss_mode="upweight_ans", answer_weight=4.0, return_metrics=True
        )
    # "72" has 2 value tokens, 1 <|im_end|> stop token, 1 trailing \n (masked)
    assert m_mf["n_answer_tokens"] == 2
    assert m_mf["n_stop_tokens"] == 1
    assert m_mf["n_trailing_tokens"] == 1
    # upweight_ans gives 4.0 to the 2 answer digits and ONLY 1.0 to <|im_end|> (0.0 to trailing \n)
    expected_ua = (2 * 4.0 * m_ua["loss_answer"] + 1 * 1.0 * m_ua["loss_stop"]) / (2 * 4.0 + 1.0)
    assert abs(float(l_ua) - expected_ua) < 1e-4


def test_final_stage_fixed_latent_aligns_2_step_and_6_step_items():
    ex2 = {"id": "s2", "question": "Q2", "steps": ["a", "b"], "answer": "10"}
    ex6 = {"id": "s6", "question": "Q6", "steps": ["1", "2", "3", "4", "5", "6"], "answer": "20"}
    f2 = latent_data.format_stage_example(ex2, stage=4, c_latent=4, final_all_latent=True, fixed_n_latent=16)
    f6 = latent_data.format_stage_example(ex6, stage=4, c_latent=4, final_all_latent=True, fixed_n_latent=16)
    assert f2["n_latent"] == 16 and f2["target_reasoning"] == ""
    assert f6["n_latent"] == 16 and f6["target_reasoning"] == ""


def test_fp16_base_lora_train_norms_stays_finite_no_nan(smoke_tok):
    """Regression test for T4 fp16 base + train_norms=True (audit critical finding #2)."""
    base_fp16 = _make_tiny_qwen3(seed=10, dtype=torch.float16)
    lora_model = train_latent.attach_latent_lora(base_fp16, r=4, alpha=8, dropout=0.0, train_norms=True)

    # Every trainable parameter (LoRA + unfrozen RMSNorms) MUST be fp32!
    trainable = [p for p in lora_model.parameters() if p.requires_grad]
    assert trainable
    assert all(p.dtype == torch.float32 for p in trainable), "fp16 trainable param would NaN in AdamW!"

    opt = torch.optim.AdamW(trainable, lr=1e-4)
    synth = latent_data.make_synthetic_examples(2)
    ex = latent_data.format_stage_example(synth[0], stage=1, c_latent=2)

    lora_model.train()
    for _step in range(5):
        opt.zero_grad(set_to_none=True)
        loss = train_latent.coconut_loss(lora_model, smoke_tok, ex, latent_mode="rms_match", loss_mode="mask_format")
        assert torch.isfinite(loss), f"non-finite loss on fp16 base + fp32 norms: {loss}"
        loss.backward()
        for p in trainable:
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        opt.step()
        for p in trainable:
            assert torch.isfinite(p).all()

    # Also verify raw fp16 trainable parameter is loudly rejected by _validate_trainable_dtypes
    bad_p = torch.nn.Parameter(torch.ones(4, dtype=torch.float16))
    with pytest.raises(ValueError, match="trainable fp16"):
        train_latent._validate_trainable_dtypes([bad_p], lr=1e-4)


def test_bf16_master_weights_guard_and_fp32_autocast_updates_norms(smoke_tok):
    """Regression test for L4/A100 bf16 Full FT stagnation (audit critical finding #1)."""
    # 1. Raw bf16 Full FT at lr=3e-5 MUST be rejected loudly by _validate_trainable_dtypes
    bf16_model = _make_tiny_qwen3(seed=11, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="trainable bf16"):
        train_latent._validate_trainable_dtypes(list(bf16_model.parameters()), lr=3e-5)

    # 2. fp32 master weights + bf16 autocast MUST actually move norm weights at lr=3e-5
    fp32_model = _make_tiny_qwen3(seed=11, dtype=torch.float32)
    norm_before = {
        n: p.detach().clone() for n, p in fp32_model.named_parameters() if "norm" in n.lower()
    }
    opt = torch.optim.AdamW(fp32_model.parameters(), lr=3e-5)
    synth = latent_data.make_synthetic_examples(2)
    ex = latent_data.format_stage_example(synth[0], stage=1, c_latent=2)

    fp32_model.train()
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            loss = train_latent.coconut_loss(fp32_model, smoke_tok, ex, latent_mode="rms_match", loss_mode="mask_format")
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()

    moved = sum(
        1 for n, p in fp32_model.named_parameters()
        if n in norm_before and not torch.equal(p.detach(), norm_before[n])
    )
    assert moved == len(norm_before), "fp32 master weights + bf16 autocast must update all norm weights!"


def test_strict_grader_rejects_lucky_numbers_in_unparsed_paragraphs():
    assert train_latent._answers_match("72 dollars", "72", parsed=True) is True
    assert train_latent._answers_match("20%", "20", parsed=True) is True
    assert train_latent._answers_match("$60", "60", parsed=True) is True
    assert train_latent._answers_match("72", "72", parsed=False) is True
    # Capped CoT text with NO ANSWER: line containing the gold number must be rejected!
    assert train_latent._answers_match(
        "She starts with 5 apples and buys 12 more, then gives away 3...", "5", parsed=False
    ) is False
    # Even parsed ANSWER: line with a full equation / multiple numbers must not match first number
    assert train_latent._answers_match("5 + 10 = 15", "5", parsed=True) is False


def test_nonfinite_logits_counted_never_silently_dropped(monkeypatch, smoke_tok):
    model = _make_tiny_qwen3(seed=3)
    synth = latent_data.make_synthetic_examples(2)
    ex = latent_data.format_stage_example(synth[0], stage=1, c_latent=2)

    orig_linear = torch.nn.functional.linear

    def _poison_linear(inp, weight, bias=None):
        out = orig_linear(inp, weight, bias)
        if weight.shape[0] == 256:
            out = out.clone()
            out[..., 0] = float("nan")
        return out

    monkeypatch.setattr(torch.nn.functional, "linear", _poison_linear)
    loss, metrics = train_latent.coconut_loss(
        model, smoke_tok, ex, latent_mode="rms_match", loss_mode="mask_format", return_metrics=True
    )
    assert metrics["nonfinite_logits"] > 0
    assert not torch.isfinite(loss)


def test_checkpoint_selection_uses_exact_match_not_cross_stage_val_loss(monkeypatch, tmp_path, smoke_tok):
    model = _make_tiny_qwen3(seed=4)
    synth = latent_data.make_synthetic_examples(4)

    # Stage 0 skips expensive intermediate EM decode by default (eval_intermediate_em=False);
    # only the 3 epochs of final stage 1 run eval_gsm8k_latent.
    em_seq = iter([0.40, 0.80, 0.50])
    vl_seq = iter([0.10, 0.50, 0.45, 0.20])
    em_calls = []

    def fake_eval_gsm8k(model, tok, val_examples, **kw):
        acc = next(em_seq)
        em_calls.append(acc)
        return {
            "n": len(val_examples),
            "correct": int(round(acc * len(val_examples))),
            "accuracy": acc,
            "n_latent": kw.get("n_latent", 0),
            "results": [],
        }

    def fake_val_losses(*args, **kwargs):
        vl = next(vl_seq)
        return {"val_loss": vl, "val_loss_reasoning": vl, "val_loss_answer": vl, "val_nonfinite": 0}

    monkeypatch.setattr(train_latent, "eval_gsm8k_latent", fake_eval_gsm8k)
    monkeypatch.setattr(train_latent, "_eval_val_losses", fake_val_losses)

    summary = train_latent.train_curriculum(
        model,
        smoke_tok,
        synth[:2],
        synth[2:],
        str(tmp_path),
        stages=(0, 1),
        epochs_per_stage=(1.0, 3.0),
        c_latent=2,
        grad_accum=2,
        latent_mode="rms_match",
        loss_mode="mask_format",
        reset_optimizer_each_stage=True,
        log_every=1,
    )
    assert len(em_calls) == 3  # intermediate stage 0 skipped EM decode; final stage ran 3 epochs
    assert summary["best_stage"] == 1 and summary["best_epoch"] == 2
    assert summary["best_val_exact_match"] == pytest.approx(0.80)
    assert summary["optimizer_resets"] == 2


@pytest.mark.parametrize("use_lora", [False, True])
def test_per_stage_resume_mid_arm_continues_cleanly(monkeypatch, tmp_path, smoke_tok, use_lora):
    """Simulate an actual disconnect after stage 0 (when best_ans_loss is None) and confirm stage 1 resumes cleanly."""
    synth = latent_data.make_synthetic_examples(4)
    out = str(tmp_path / f"arm_resume_{'lora' if use_lora else 'full'}")

    def _build_model():
        m = _make_tiny_qwen3(seed=6)
        return train_latent.attach_latent_lora(m, r=4, alpha=8, train_norms=True) if use_lora else m

    # First run: crash right as stage 1 starts (after stage 0 wrote resume_latest + resume_state.json)
    orig_step0 = train_latent.check_first_latent_step_grad

    def _boom_on_stage1(*args, **kwargs):
        raise KeyboardInterrupt("simulated colab disconnect at stage 1")

    monkeypatch.setattr(train_latent, "check_first_latent_step_grad", _boom_on_stage1)
    with pytest.raises(KeyboardInterrupt, match="simulated colab disconnect"):
        train_latent.train_curriculum(
            _build_model(), smoke_tok, synth[:2], synth[2:], out,
            stages=(0, 1), epochs_per_stage=(1.0, 1.0), c_latent=2, grad_accum=2,
            latent_mode="res_proj", loss_mode="mask_format", eval_max_new=4,
            save_intermediate_stages=False, resume_stages=True, log_every=1,
        )

    # Verify resume_state.json exists and has best_ans_loss=None (the real pre-final-stage state!)
    rstate_path = os.path.join(out, "resume_state.json")
    assert os.path.isfile(rstate_path)
    with open(rstate_path, encoding="utf-8") as f:
        rstate = json.load(f)
    assert rstate["completed_stage_idx"] == 0
    assert rstate["best_ans_loss"] is None

    # Second run: restore normal execution and resume cleanly from stage 1
    monkeypatch.setattr(train_latent, "check_first_latent_step_grad", orig_step0)
    m_resumed = _build_model()
    s_full = train_latent.train_curriculum(
        m_resumed, smoke_tok, synth[:2], synth[2:], out,
        stages=(0, 1), epochs_per_stage=(1.0, 1.0), c_latent=2, grad_accum=2,
        latent_mode="res_proj", loss_mode="mask_format", eval_max_new=4,
        save_intermediate_stages=False, resume_stages=True, log_every=1,
    )
    # Temporary resume artifacts must be cleaned up on normal completion
    assert not os.path.exists(rstate_path)
    assert not os.path.exists(os.path.join(out, "resume_latest"))
    assert len(s_full["stage_summaries"]) == 2
    assert s_full["best_stage"] == 1


def test_stale_resume_refused_in_track_c_and_value_chain(tmp_path):
    # 1. Track C refuses stale arm_result.json when config changes
    tc_dir = str(tmp_path / "tc")
    run_track_c.run_matrix(out_dir=tc_dir, arms=("no_cot_direct",), smoke=True, seed=0, lr_full=3e-5)
    with pytest.raises(RuntimeError, match="Stale arm_result.json"):
        run_track_c.run_matrix(out_dir=tc_dir, arms=("no_cot_direct",), smoke=True, seed=0, lr_full=1e-4)

    # 2. value_test refuses stale value_rows.jsonl when arms change
    m = _make_tiny_qwen3(seed=0).eval()
    tok = bench_obf._TinyTok()
    pairs = value_test.make_pairs(0)[:1]
    v_dir = str(tmp_path / "val")
    value_test.run_value_test(m, tok, v_dir, arms=[dict(name="mem_full", kind="mem", sel=None)], pairs=pairs)
    with pytest.raises(RuntimeError, match="different config"):
        value_test.run_value_test(
            m, tok, v_dir,
            arms=[dict(name="mem_full", kind="mem", sel=None), dict(name="reader_64", kind="mem", sel="reader", n=4, restamp=True, pool=0)],
            pairs=pairs,
        )

    # 3. chain_test refuses stale chain_rows.jsonl when arms change
    c_dir = str(tmp_path / "ch")
    items = chain_test.make_items(0)[:1]
    chain_test.run_chain_test(m, tok, c_dir, items=items, arms=["join_indep"])
    with pytest.raises(RuntimeError, match="different config"):
        chain_test.run_chain_test(m, tok, c_dir, items=items, arms=["join_indep", "join_reader"])


# ===========================================================================
# TRACK B: Exact Paper OBF math, invariants, paired gate, & Hive guards
# ===========================================================================


def test_obf_math_orthogonality_exact_paper_default():
    torch.manual_seed(0)
    B, N_del, d = 12, 40, 32  # B < d -> exact QR Eq. (2)-(6)
    v_keep = torch.randn(B, d)
    v_del = torch.randn(N_del, 4) @ torch.randn(4, d) + 0.1 * torch.randn(N_del, d)
    a_keep = torch.rand(B) + 0.1
    a_del = torch.rand(N_del) + 0.1

    d_eigh, st_eigh = kv._obf_residual_delta(v_keep, v_del, a_keep, a_del, pca_rank=4, svd_method="gram_eigh")
    d_svd, st_svd = kv._obf_residual_delta(v_keep, v_del, a_keep, a_del, pca_rank=4, svd_method="exact_svd")
    d_sub, st_sub = kv._obf_residual_delta(v_keep, v_del, a_keep, a_del, pca_rank=4, svd_method="subspace_iter", n_iter=3)

    assert st_eigh["applied"] and st_svd["applied"] and st_sub["applied"]
    proj_err = float((v_keep @ d_eigh).norm() / (v_keep.norm() * d_eigh.norm()))
    assert proj_err < 1e-5
    assert torch.allclose(d_eigh, d_svd, atol=1e-5, rtol=1e-4)
    assert float(torch.nn.functional.cosine_similarity(d_sub[None], d_svd[None]).item()) > 0.995

    # Default span_energy=1.0 skips OBF when B >= d (exact paper behavior, no in-span double-counting!)
    v_full = torch.randn(40, 16)
    v_d2 = torch.randn(20, 16)
    d_skip, st_skip = kv._obf_residual_delta(v_full, v_d2, torch.ones(40), torch.ones(20), pca_rank=2)
    assert st_skip["applied"] is False and float(d_skip.norm()) == 0.0


@pytest.mark.parametrize("granularity", ["global", "layer", "head"])
def test_keep_obf_sinks_untouched_non_mutating_and_join_compatible(tiny_model, granularity):
    a_ids = torch.randint(10, 200, (1, 48), dtype=torch.long)
    b_ids = torch.randint(10, 200, (1, 12), dtype=torch.long)
    c_ids = torch.randint(10, 200, (1, 8), dtype=torch.long)

    mem_a, _, _ = kv.run(tiny_model, a_ids, logits=None)
    mem_b, _, _ = kv.run(tiny_model, b_ids, logits=None)
    snap_a = [(k.clone(), v.clone()) for k, v in kv.cache_layers(mem_a.cache)]
    snap_pos = mem_a.pos.clone()

    g_s, h_s = kv.reader_scores_detailed(tiny_model, mem_a, c_ids)
    assert torch.allclose(g_s, kv.reader_scores(tiny_model, mem_a, c_ids), atol=1e-5)

    # n=4 < head_dim=8 so exact paper OBF (span_energy=1.0) fires genuinely!
    comp, st = kv.keep_obf(
        mem_a, h_s, 4, model=tiny_model, lo=kv.SINKS, granularity=granularity,
        pca_rank=2, restamp_slots=True, return_stats=True,
    )
    assert torch.equal(mem_a.pos, snap_pos)
    for (k_cur, v_cur), (k_old, v_old) in zip(kv.cache_layers(mem_a.cache), snap_a):
        assert torch.equal(k_cur, k_old) and torch.equal(v_cur, v_old)

    assert comp.slots == kv.SINKS + 4 and comp.next_pos == comp.slots
    assert st["applied_heads"] > 0 and st["mean_ivn"] > 0.0
    for (k_c, v_c), (k_old, v_old) in zip(kv.cache_layers(comp.cache), snap_a):
        assert torch.equal(v_c[:, :, : kv.SINKS, :], v_old[:, :, : kv.SINKS, :])
        assert torch.allclose(k_c[:, :, : kv.SINKS, :], k_old[:, :, : kv.SINKS, :], atol=1e-6)

    joined = kv.join(tiny_model, comp, mem_b)
    toks, _ = kv.decode(tiny_model, joined, c_ids, max_new=4, stop_ids=[])
    assert len(toks) == 4


def test_track_b_gate_separates_obf_from_selector_granularity():
    # Case 1: Per-layer selector wins over global reader, but L-OBF == L-drop -> MUST NOT credit OBF!
    val_sel_only = {
        "reader_64": {"acc": 0.40}, "l_drop_64": {"acc": 0.70}, "l_obf_64": {"acc": 0.70},
        "reader_128": {"acc": 0.67}, "l_drop_128": {"acc": 0.85},
    }
    ch_sel_only = {
        "join_reader_64": {"v": 0.40, "w": 0.40}, "join_l_drop_64": {"v": 0.70, "w": 0.70}, "join_l_obf_64": {"v": 0.70, "w": 0.70},
        "join_reader": {"v": 0.64, "w": 0.67}, "join_l_drop_128": {"v": 0.80, "w": 0.82},
    }
    g_sel = bench_obf.evaluate_track_b_gate(val_sel_only, ch_sel_only, {"passed": True})
    assert g_sel["passed"] is False and g_sel["decision"] == "PROMOTE_SELECTOR_ONLY"

    # Case 2: OBF genuinely beats its OWN matched drop selector by >= 0.05 on both value & chain -> PROMOTE_OBF
    val_obf_win = {"l_drop_64": {"acc": 0.60}, "l_obf_64": {"acc": 0.72}}
    ch_obf_win = {"join_l_drop_64": {"v": 0.58, "w": 0.60}, "join_l_obf_64": {"v": 0.68, "w": 0.70}}
    g_win = bench_obf.evaluate_track_b_gate(val_obf_win, ch_obf_win, {"passed": True})
    assert g_win["passed"] is True and g_win["decision"] == "PROMOTE_OBF"


def test_track_c_go_nogo_gate_dev_selected_and_cross_item_required():
    # Missing data -> INCOMPLETE
    assert run_track_c.evaluate_go_nogo({})["decision"] == "INCOMPLETE"

    # Zero/shuffle drop big, BUT cross_item donor drop is tiny -> MUST FAIL (OOD shock only!)
    fake_ood_only = {
        "no_cot_direct": {"eval_dev": {"accuracy": 0.25}, "eval_test": {"accuracy": 0.25}},
        "latent_rms": {
            "eval_dev": {"accuracy": 0.45},
            "eval_test": {"accuracy": 0.42},
            "ablation_drop_cross_item": 0.01,
            "ablation_drop_zero": 0.25,
            "ablation_drop_shuffle": 0.22,
        },
    }
    g_ood = run_track_c.evaluate_go_nogo(fake_ood_only)
    assert g_ood["passed"] is False and g_ood["decision"] == "NO_GO_DIAGNOSE"

    # Dev selects latent_raw (0.44 dev), NOT latent_rms (0.38 dev even if 0.50 test -> no test peeking!)
    fake_dev_pick = {
        "no_cot_direct": {"eval_dev": {"accuracy": 0.25}, "eval_test": {"accuracy": 0.25}},
        "latent_raw": {
            "eval_dev": {"accuracy": 0.44},
            "eval_test": {"accuracy": 0.40},
            "ablation_drop_cross_item": 0.14,
            "ablation_drop_zero": 0.20,
            "ablation_drop_shuffle": 0.18,
        },
        "latent_rms": {
            "eval_dev": {"accuracy": 0.38},
            "eval_test": {"accuracy": 0.55},
            "ablation_drop_cross_item": 0.20,
        },
        "latent_lora_r64": {"eval_dev": {"accuracy": 0.37}, "eval_test": {"accuracy": 0.36}},
    }
    g_ok = run_track_c.evaluate_go_nogo(fake_dev_pick)
    assert g_ok["passed"] is True and g_ok["decision"] == "GO_TO_4B"
    assert g_ok["dev_selected_arm"] == "latent_raw"
    assert g_ok["dev_selected_test_acc"] == pytest.approx(0.40)


@pytest.mark.parametrize("compress_mode", ["drop", "drop_layer", "drop_head", "obf", "obf_layer", "obf_head"])
def test_latent_pool_compress_modes_and_unpooled_default(monkeypatch, tiny_model, compress_mode):
    monkeypatch.setenv("HIVE_LATENT_KV_COMPRESS", compress_mode)
    assert latent_pool.get_kv_compress_mode() == compress_mode

    pool = latent_pool.LatentMemoryPool(max_total_slots=4096, offload_to_cpu=True)
    c1, _, _ = kv.run(tiny_model, torch.randint(10, 200, (1, 30), dtype=torch.long))
    c2, _, _ = kv.run(tiny_model, torch.randint(10, 200, (1, 30), dtype=torch.long))
    pool.put("c1", c1, parent_id="p")
    pool.put("c2", c2, parent_id="p")

    joined = pool.get_joined(tiny_model, ["c1", "c2"], [15, 25, 35, 45], max_slots_per_child=8)
    assert joined is not None and joined.slots == 16
    _, lg, _ = kv.run(tiny_model, torch.tensor([[15, 25, 35, 45]], dtype=torch.long), joined)
    assert torch.isfinite(lg).all()


def test_hive_safety_res_proj_rejected_at_startup_and_stamp_default_drop(monkeypatch):
    # HIVE_LATENT_MODE=res_proj must fail fast at startup (no Hive res_proj loader wired yet!)
    monkeypatch.setenv("HIVE_LATENT_MODE", "res_proj")
    with pytest.raises(ValueError, match="HIVE_LATENT_MODE"):
        latent_bridge.get_latent_think_mode()

    # Setting HIVE_LATENT_KV_COMPRESS=drop explicitly must match unset in bench_runner stamp!
    monkeypatch.delenv("HIVE_LATENT_KV_COMPRESS", raising=False)
    s_unset = bench_runner._run_stamp(0)
    monkeypatch.setenv("HIVE_LATENT_KV_COMPRESS", "drop")
    s_default = bench_runner._run_stamp(0)
    assert s_unset == s_default
    monkeypatch.setenv("HIVE_LATENT_KV_COMPRESS", "obf_layer")
    s_obf = bench_runner._run_stamp(0)
    assert s_obf.get("HIVE_LATENT_KV_COMPRESS") == "obf_layer"


def test_latent_next_colab_notebook_valid_json_ast_and_safety():
    nb_path = os.path.join(LATENT_DIR, "latent_next_colab.ipynb")
    assert os.path.isfile(nb_path)
    with open(nb_path, encoding="utf-8") as f:
        nb = json.load(f)
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 5
    full_code = []
    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        ast.parse(src, filename=f"latent_next_colab.ipynb:cell-{idx}")
        full_code.append(src)
    joined = "\n".join(full_code)
    assert "expandable_segments:True" in joined
    assert "latent/smoke_cpu.py" in joined
    assert "latent/train_latent.py" in joined
    assert "latent/bench_obf.py" in joined
    assert "latent/run_track_c.py" in joined
    assert "--n-dev" in joined and "--n-test" in joined
    assert "reasoning_benchmark" not in joined


@pytest.mark.parametrize("latent_mode", ["raw", "rms_match", "res_proj", "soft_proj"])
@pytest.mark.parametrize("stage", [0, 2])
@pytest.mark.parametrize("loss_mode", ["mask_format", "upweight_ans"])
def test_coconut_loss_batch_exact_forward_and_backward_parity(smoke_tok, latent_mode, stage, loss_mode):
    """Batched coconut_loss_batch with varying prefix & target lengths matches single-item loss & grads."""
    # Construct 4 examples with distinctly different prefix AND target lengths so both left- and right-padding fire
    base_examples = [
        {"id": "v0", "question": "Q1?", "steps": ["a = 1", "b = 2", "c = 3"], "answer": "3"},
        {"id": "v1", "question": "A much longer question with extra words here to force left padding?", "steps": ["step one is long", "step two", "step three extra"], "answer": "42"},
        {"id": "v2", "question": "Mid length question?", "steps": ["x = 5", "y = 6", "z = 7", "w = 8"], "answer": "100"},
        {"id": "v3", "question": "Short?", "steps": ["s1", "s2"], "answer": "9"},
    ]
    ex_stages = [
        latent_data.format_stage_example(ex, stage=stage, c_latent=2)
        for ex in base_examples
    ]
    # Verify test genuinely exercises unequal prefix lengths and target lengths
    p_lens = {len(smoke_tok.encode(e["prefix"], add_special_tokens=False)) for e in ex_stages}
    t_lens = {len(smoke_tok.encode(e["target"], add_special_tokens=False)) for e in ex_stages}
    assert len(p_lens) >= 3 and len(t_lens) >= 2

    m_single = _make_tiny_qwen3(seed=11)
    m_batch = _make_tiny_qwen3(seed=11)
    rp_single = kv.LatentResProj(hidden_size=32, init_scale=1e-2) if latent_mode == "res_proj" else None
    rp_batch = kv.LatentResProj(hidden_size=32, init_scale=1e-2) if latent_mode == "res_proj" else None
    if rp_single is not None:
        rp_batch.load_state_dict(rp_single.state_dict())

    # 1. Single-item reference pass
    m_single.zero_grad(set_to_none=True)
    if rp_single is not None:
        rp_single.zero_grad(set_to_none=True)
    ref_metrics = []
    ref_total = 0.0
    for ex_s in ex_stages:
        loss_i, m_i = train_latent.coconut_loss(
            m_single, smoke_tok, ex_s,
            latent_mode=latent_mode, res_proj=rp_single,
            loss_mode=loss_mode, answer_weight=4.0, return_metrics=True,
        )
        (loss_i / len(ex_stages)).backward()
        ref_metrics.append(m_i)
        ref_total += float(loss_i.detach().item())

    # 2. Batched pass
    m_batch.zero_grad(set_to_none=True)
    if rp_batch is not None:
        rp_batch.zero_grad(set_to_none=True)
    loss_sum, b_metrics, n_ov = train_latent.coconut_loss_batch(
        m_batch, smoke_tok, ex_stages,
        latent_mode=latent_mode, res_proj=rp_batch,
        loss_mode=loss_mode, answer_weight=4.0,
    )
    assert n_ov == 0 and loss_sum is not None
    (loss_sum / len(ex_stages)).backward()

    # Forward per-item loss & norm parity
    assert float(loss_sum.detach().item()) == pytest.approx(ref_total, abs=1e-4, rel=1e-4)
    for rm, bm in zip(ref_metrics, b_metrics):
        assert bm["valid"] is True
        assert bm["loss_total"] == pytest.approx(rm["loss_total"], abs=1e-4, rel=1e-4)
        assert bm["loss_answer"] == pytest.approx(rm["loss_answer"], abs=1e-4, rel=1e-4)
        assert bm["h_norm_min"] == pytest.approx(rm["h_norm_min"], abs=1e-4, rel=1e-4)
        assert bm["h_norm_max"] == pytest.approx(rm["h_norm_max"], abs=1e-4, rel=1e-4)
        assert bm["e_norm_min"] == pytest.approx(rm["e_norm_min"], abs=1e-4, rel=1e-4)
        assert bm["e_norm_max"] == pytest.approx(rm["e_norm_max"], abs=1e-4, rel=1e-4)

    # Backward gradient parity across every parameter
    for (n1, p1), (n2, p2) in zip(m_single.named_parameters(), m_batch.named_parameters()):
        assert n1 == n2
        if p1.grad is None:
            assert p2.grad is None
        else:
            assert p2.grad is not None
            max_diff = float((p1.grad - p2.grad).abs().max().item())
            assert max_diff < 1e-4, f"grad mismatch on {n1}: max_diff={max_diff}"
    if rp_single is not None:
        for (n1, p1), (n2, p2) in zip(rp_single.named_parameters(), rp_batch.named_parameters()):
            if p1.grad is None:
                assert p2.grad is None
            else:
                assert p2.grad is not None
                max_diff = float((p1.grad - p2.grad).abs().max().item())
                assert max_diff < 1e-4, f"res_proj grad mismatch on {n1}: max_diff={max_diff}"


def test_coconut_loss_batch_lora_parity(smoke_tok):
    """Batched coconut_loss_batch matches single-item coconut_loss under PEFT LoRA + trainable norms."""
    base_examples = [
        {"id": "l0", "question": "Q1?", "steps": ["a = 1", "b = 2", "c = 3"], "answer": "3"},
        {"id": "l1", "question": "Longer prompt for LoRA left padding check?", "steps": ["s1 long", "s2", "s3"], "answer": "42"},
        {"id": "l2", "question": "Short?", "steps": ["x = 5", "y = 6"], "answer": "11"},
    ]
    ex_stages = [latent_data.format_stage_example(ex, stage=2, c_latent=2) for ex in base_examples]

    torch.manual_seed(17)
    m_single = train_latent.attach_latent_lora(_make_tiny_qwen3(seed=17), r=4, alpha=8, dropout=0.0, train_norms=True)
    torch.manual_seed(17)
    m_batch = train_latent.attach_latent_lora(_make_tiny_qwen3(seed=17), r=4, alpha=8, dropout=0.0, train_norms=True)

    m_single.zero_grad(set_to_none=True)
    ref_total = 0.0
    for ex_s in ex_stages:
        loss_i = train_latent.coconut_loss(m_single, smoke_tok, ex_s, latent_mode="rms_match", loss_mode="mask_format")
        (loss_i / len(ex_stages)).backward()
        ref_total += float(loss_i.detach().item())

    m_batch.zero_grad(set_to_none=True)
    loss_sum, m_list, n_ov = train_latent.coconut_loss_batch(
        m_batch, smoke_tok, ex_stages, latent_mode="rms_match", loss_mode="mask_format"
    )
    assert n_ov == 0 and loss_sum is not None and all(m["valid"] for m in m_list)
    (loss_sum / len(ex_stages)).backward()

    assert float(loss_sum.detach().item()) == pytest.approx(ref_total, abs=1e-4, rel=1e-4)
    checked = 0
    for (n1, p1), (n2, p2) in zip(m_single.named_parameters(), m_batch.named_parameters()):
        if not p1.requires_grad:
            continue
        assert p1.grad is not None and p2.grad is not None
        max_diff = float((p1.grad - p2.grad).abs().max().item())
        assert max_diff < 1e-4, f"LoRA grad mismatch on {n1}: max_diff={max_diff}"
        checked += 1
    assert checked > 0


def test_train_curriculum_micro_batch_parity_and_oom_halving(monkeypatch, tmp_path, smoke_tok):
    """micro_batch_size=4 matches micro_batch_size=1 weights AND cleanly halves on OOM without losing items."""
    base_examples = [
        {"id": "t0", "question": "Q1?", "steps": ["a = 1", "b = 2", "c = 3"], "answer": "3"},
        {"id": "t1", "question": "Longer question here for left padding?", "steps": ["s1 long", "s2"], "answer": "7"},
        {"id": "t2", "question": "Mid question?", "steps": ["x = 4", "y = 5", "z = 6"], "answer": "15"},
        {"id": "t3", "question": "Short?", "steps": ["p = 1", "q = 2"], "answer": "3"},
    ]
    val_examples = base_examples[:2]

    # Reference: micro_batch_size=1
    m_ref = _make_tiny_qwen3(seed=19)
    train_latent.train_curriculum(
        m_ref, smoke_tok, base_examples, val_examples, str(tmp_path / "ref_bs1"),
        stages=(0, 1), epochs_per_stage=(1.0, 1.0), c_latent=2, grad_accum=4,
        micro_batch_size=1, latent_mode="rms_match", loss_mode="mask_format",
        eval_max_new=4, save_intermediate_stages=False, resume_stages=False, seed=7,
    )

    # Batched + injected OOM on batch size > 2 -> must auto-halve 4 -> 2, retry cleanly, 0 skipped_oom!
    m_oom = _make_tiny_qwen3(seed=19)
    orig_batch = train_latent.coconut_loss_batch
    oom_triggers = {"count": 0}

    def _flaky_batch(*args, **kwargs):
        sub = args[2]
        if len(sub) > 2:
            oom_triggers["count"] += 1
            raise torch.cuda.OutOfMemoryError("synthetic OOM at bs>2")
        return orig_batch(*args, **kwargs)

    monkeypatch.setattr(train_latent, "coconut_loss_batch", _flaky_batch)
    summary_oom = train_latent.train_curriculum(
        m_oom, smoke_tok, base_examples, val_examples, str(tmp_path / "oom_bs4"),
        stages=(0, 1), epochs_per_stage=(1.0, 1.0), c_latent=2, grad_accum=4,
        micro_batch_size=4, latent_mode="rms_match", loss_mode="mask_format",
        eval_max_new=4, save_intermediate_stages=False, resume_stages=False, seed=7,
    )
    assert oom_triggers["count"] == 1  # triggered once, immediately halved to 2 for rest of run
    assert summary_oom["skipped_oom"] == 0
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_oom.named_parameters()):
        max_diff = float((p1 - p2).abs().max().item())
        assert max_diff < 1e-4, f"weight drift after OOM-halved micro-batching on {n1}: {max_diff}"

    # Verify _eval_val_losses batched == unbatched
    ev1 = train_latent._eval_val_losses(
        m_ref, smoke_tok, base_examples, stage=1, c_latent=2,
        latent_mode="rms_match", res_proj=None, loss_mode="mask_format",
        answer_weight=4.0, tau=1.0, max_tokens=512, eval_batch_size=1,
    )
    ev4 = train_latent._eval_val_losses(
        m_ref, smoke_tok, base_examples, stage=1, c_latent=2,
        latent_mode="rms_match", res_proj=None, loss_mode="mask_format",
        answer_weight=4.0, tau=1.0, max_tokens=512, eval_batch_size=4,
    )
    assert ev4["val_loss"] == pytest.approx(ev1["val_loss"], abs=1e-5)
    assert ev4["val_loss_answer"] == pytest.approx(ev1["val_loss_answer"], abs=1e-5)


def test_coconut_loss_batch_isolates_nan_item_without_poisoning_valid_grads(monkeypatch, smoke_tok):
    """When one item in a batch produces NaN logits, valid items' gradients must stay finite and exact."""
    ex0 = latent_data.format_stage_example(
        {"id": "e0", "question": "Q1?", "steps": ["a = 1", "b = 2"], "answer": "3"}, stage=1, c_latent=2
    )
    ex1 = latent_data.format_stage_example(
        {"id": "e1", "question": "Longer question here?", "steps": ["s1", "s2"], "answer": "7"}, stage=1, c_latent=2
    )
    m_ref = _make_tiny_qwen3(seed=29)
    m_batch = _make_tiny_qwen3(seed=29)
    m_ref.train()
    m_batch.train()

    # Reference: valid item ex1 alone
    ref_loss, _ = train_latent.coconut_loss(
        m_ref, smoke_tok, ex1, latent_mode="rms_match", loss_mode="mask_format", return_metrics=True
    )
    ref_loss.backward()

    # Poison item 0's hidden state ONLY on batched calls (batch size > 1)
    backbone = train_latent._get_backbone(m_batch)
    orig_fwd = backbone.forward

    def _poison_first_in_batch(*args, **kwargs):
        out = orig_fwd(*args, **kwargs)
        if out.last_hidden_state.shape[0] > 1:
            mask = torch.zeros_like(out.last_hidden_state)
            mask[0] = float("nan")
            out.last_hidden_state = out.last_hidden_state + mask
        return out

    monkeypatch.setattr(backbone, "forward", _poison_first_in_batch)
    loss_sum, m_list, _ = train_latent.coconut_loss_batch(
        m_batch, smoke_tok, [ex0, ex1], latent_mode="rms_match", loss_mode="mask_format"
    )
    assert loss_sum is not None and torch.isfinite(loss_sum)
    assert [m["valid"] for m in m_list] == [False, True]
    loss_sum.backward()

    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_batch.named_parameters()):
        if not p1.requires_grad:
            continue
        assert p2.grad is not None and torch.isfinite(p2.grad).all(), f"NaN/Inf grad poisoned {n2}"
        assert float((p1.grad - p2.grad).abs().max().item()) < 1e-5, f"grad mismatch on {n1}"


def test_track_c_dtype_fallback_and_fingerprint_tracks_tau_and_lora_alpha(monkeypatch, tmp_path):
    # _load_fresh_model falls back to torch_dtype= when transformers rejects dtype=
    seen_kwargs = []

    class _FakeAuto:
        @staticmethod
        def from_pretrained(name, **kwargs):
            seen_kwargs.append(dict(kwargs))
            if "dtype" in kwargs:
                raise TypeError("unexpected keyword argument 'dtype'")
            return "ok-model"

    import transformers
    monkeypatch.setattr(transformers, "AutoModelForCausalLM", _FakeAuto)
    assert run_track_c._load_fresh_model("dummy", torch.float16, smoke=False, seed=0) == "ok-model"
    assert "dtype" in seen_kwargs[0] and seen_kwargs[1].get("torch_dtype") == torch.float16
    monkeypatch.undo()

    # Fingerprint changes when tau or lora_alpha changes
    r1 = run_track_c.run_matrix(
        out_dir=str(tmp_path / "m1"), arms=("latent_rms",), tau=1.0, smoke=True
    )
    fp1 = r1["arms"]["latent_rms"]["config_fingerprint"]
    with pytest.raises(RuntimeError, match="Stale arm_result.json"):
        run_track_c.run_matrix(
            out_dir=str(tmp_path / "m1"), arms=("latent_rms",), tau=0.5, smoke=True
        )
    r2 = run_track_c.run_matrix(
        out_dir=str(tmp_path / "m1"), arms=("latent_rms",), tau=0.5, overwrite_stale=True, smoke=True
    )
    assert r2["arms"]["latent_rms"]["config_fingerprint"] != fp1
