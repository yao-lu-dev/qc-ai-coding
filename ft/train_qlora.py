"""QLoRA fine-tuning of an open-weight chat model for Level A code assignment (condition 4).

  python ft/train_qlora.py --side child --split fold:0 --variant compact --seed 0
  python ft/train_qlora.py --side child --split fold:0 --variant compact --pool-n 4     # data-efficiency point

Design (kept deliberately plain so it is easy to describe in the Method section):
  * base model loaded in 4-bit NF4 (bitsandbytes), compute in bf16; LoRA on the language model's
    attention (q/k/v/o) and MLP (gate/up/down) projections; vision tower, embeddings and lm_head frozen
  * one example = chat prompt (non-thinking template) -> '{"code": "<id>"}<|im_end|>'; loss only on
    the answer tokens; batch size 1 with gradient accumulation (no padding)
  * logits are computed only for the answer positions (logits_to_keep), so a long codebook prompt
    does not cost a full-vocabulary logits tensor
Outputs: adapters/<name>/ (PEFT adapter) + train_log.json (config, per-step loss, tokens/s, peak memory).
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sft_data as S  # noqa: E402

LORA_TARGETS = {
    # full-attention layers' projections + every layer's MLP; linear-attention (Gated DeltaNet) blocks untouched
    "attn_mlp": r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
    # same + the linear-attention blocks' projections
    "all": r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkvz|in_proj_ba|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)|mlp\.(gate_proj|up_proj|down_proj))",
}


def adapter_name(a):
    cond = f"ft-{a.variant}" + (f"-pool{a.pool_n}d{a.pool_draw}" if a.pool_n else "")
    return f"{a.side}__{a.split.replace(':', '')}__{cond}__s{a.seed}{a.tag}"


def encode(tok, ex, max_len):
    prompt = tok.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tok(ex["target"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(c_ids) > max_len:
        return None
    return dict(input_ids=p_ids + c_ids, n_completion=len(c_ids))


def load_model(path, four_bit, device):
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig
    kw = dict(dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    if four_bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["visual", "lm_head", "mtp", "embed_tokens"])
        kw["device_map"] = {"": 0}
    model = AutoModelForImageTextToText.from_pretrained(path, **kw)
    if not four_bit:
        model.to(device)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True, choices=["child", "parent"])
    ap.add_argument("--split", required=True)                       # fold:N | dev
    ap.add_argument("--variant", default="compact", choices=S.VARIANTS)
    ap.add_argument("--model", default=os.environ.get("QC_BASE", "models/Qwen3.8-27B"))
    ap.add_argument("--pool-n", type=int, default=0)
    ap.add_argument("--pool-draw", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--targets", default="attn_mlp", choices=list(LORA_TARGETS))
    ap.add_argument("--max-len", type=int, default=12288)
    ap.add_argument("--max-steps", type=int, default=0, help="optimizer steps; 0 = from epochs (smoke tests)")
    ap.add_argument("--no-4bit", action="store_true", help="CPU smoke test / full-precision base")
    ap.add_argument("--out-dir", default="adapters")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = adapter_name(a)
    out = os.path.join(a.out_dir, name)
    if os.path.exists(os.path.join(out, "adapter_config.json")):
        print(f"exists, skipping: {out}"); return
    os.makedirs(out, exist_ok=True)

    from transformers import AutoTokenizer
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(a.model)

    units = S.load_units(a.side)
    test, train, fams = S.split_units(units, a.split, a.pool_n, a.pool_draw)
    leak = {u["family"] for u in train} & {u["family"] for u in test}
    assert not leak, f"test families in the training data: {leak}"
    exs = S.train_examples(train, a.side, a.variant)
    data, skipped = [], 0
    for ex in exs:
        e = encode(tok, ex, a.max_len)
        if e is None:
            skipped += 1
        else:
            data.append(e)
    n_tok = sum(len(d["input_ids"]) for d in data)
    print(f"{name}: {len(train)} train segments, {len(data)} examples ({skipped} over max_len), "
          f"{n_tok:,} tokens/epoch, mean {n_tok // max(1, len(data))}", flush=True)

    t_load = time.time()
    model = load_model(a.model, not a.no_4bit, device)
    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lcfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout, bias="none",
                      target_modules=LORA_TARGETS[a.targets], task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    n_lora = sum(p.numel() for p in model.parameters() if p.requires_grad)
    hit = sorted({re.sub(r"\.\d+\.", ".N.", n) for n, m in model.named_modules() if hasattr(m, "lora_A")})
    print(f"model loaded in {time.time() - t_load:.0f}s; LoRA params {n_lora:,}; targets: {hit}", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, fused=(device == "cuda"))
    steps_per_epoch = math.ceil(len(data) / a.grad_accum)
    total = a.max_steps or max(1, math.ceil(steps_per_epoch * a.epochs))
    warm = max(1, int(a.warmup_frac * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    rng = random.Random(a.seed)
    order = []
    while len(order) < total * a.grad_accum:
        idx = list(range(len(data))); rng.shuffle(idx); order += idx
    model.train()
    log, t0, tok_seen = [], time.time(), 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for step in range(total):
        loss_sum, n_c = 0.0, 0
        batch = [data[i] for i in order[step * a.grad_accum:(step + 1) * a.grad_accum]]
        n_c_total = sum(d["n_completion"] for d in batch)
        for d in batch:
            ids = torch.tensor([d["input_ids"]], device=device)
            k = d["n_completion"]
            outp = model(input_ids=ids, logits_to_keep=k + 1, use_cache=False)
            logits = outp.logits[:, :-1, :].float()          # positions predicting the k answer tokens
            target = ids[:, -k:]
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1),
                                                     reduction="sum") / n_c_total
            loss.backward()
            loss_sum += loss.item() * n_c_total; n_c += k; tok_seen += ids.numel()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        el = time.time() - t0
        rec = dict(step=step + 1, loss=loss_sum / max(1, n_c), lr=sched.get_last_lr()[0], tokens=tok_seen,
                   elapsed_s=round(el, 1), tok_per_s=round(tok_seen / max(el, 1e-9), 1))
        if device == "cuda":
            rec["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        log.append(rec)
        if step % 5 == 0 or step == total - 1:
            eta = el / (step + 1) * (total - step - 1)
            print(f"step {step + 1}/{total} loss {rec['loss']:.4f} lr {rec['lr']:.2e} "
                  f"{rec['tok_per_s']} tok/s {rec.get('peak_mem_gb', '')}GB eta {eta / 60:.1f} min", flush=True)

    model.save_pretrained(out)
    meta = dict(name=name, side=a.side, split=a.split, variant=a.variant, base=a.model, seed=a.seed,
                train_families=sorted({u["family"] for u in train}), test_families=sorted({u["family"] for u in test}),
                pool_families=fams,
                n_train_segments=len(train), n_examples=len(data), skipped_over_max_len=skipped,
                tokens_per_epoch=n_tok, epochs=a.epochs, optimizer_steps=total, grad_accum=a.grad_accum,
                lr=a.lr, warmup_steps=warm, lora=dict(r=a.r, alpha=a.alpha, dropout=a.dropout, targets=a.targets,
                                                       n_params=n_lora), four_bit=not a.no_4bit,
                train_wall_s=round(time.time() - t0, 1), final_loss=log[-1]["loss"],
                peak_mem_gb=log[-1].get("peak_mem_gb"), torch=torch.__version__, log=log)
    json.dump(meta, open(os.path.join(out, "train_log.json"), "w"), indent=1)
    print(json.dumps({k: meta[k] for k in ("name", "n_examples", "tokens_per_epoch", "optimizer_steps",
                                           "train_wall_s", "final_loss", "peak_mem_gb")}))


if __name__ == "__main__":
    main()
