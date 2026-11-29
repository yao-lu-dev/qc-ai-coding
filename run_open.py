"""Level A runner for open-weight models (Qwen3.8-27B): condition 5 (zero-shot), condition 2 with the
open model (retrieval-augmented few-shot) and condition 4 (fine-tuned LoRA adapters).

  # condition 5: same prompt as the GPT zero-shot runs, Qwen default thinking mode
  python run_open.py --side child --splits fold:0 fold:1 fold:2 fold:3 fold:4 --cond zs --run 0
  # condition 2 with Qwen
  python run_open.py --side child --splits fold:0 --cond knn --k 8 --retriever qwen3-emb-0.6b --run 0
  # condition 4: one adapter per fold (and per seed = run index)
  python run_open.py --side child --splits fold:0 fold:1 --cond ft --variant compact --run 0 \
      --adapter-pattern "adapters/{side}__{split}__ft-compact__s{run}"
  # condition 4, main run: one adapter trained on 16 families (split 'holdout'), written per test fold
  python run_open.py --side child --splits fold:3 fold:4 --cond ft --variant full-nosrc --run 0 \
      --adapter-pattern "adapters/{side}__holdout__ft-full-nosrc__s{run}"

Backends: vllm (GPU, the real runs) | hf (transformers generate; CPU smoke tests only).
Output files have the same layout as run_openai.py, so evaluate.py / summarize.py / compare.py work unchanged:
  runs/<side>__<fold>__<cond>__<model-tag>__<mode>__r<run>.jsonl  (+ .meta.json)
"""
import argparse
import json
import os
import re
import sys
import time

import codebook as cb
import prompts as P

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ft"))
import sft_data as S  # noqa: E402

# Qwen3.8 model card, recommended sampling ("use the defaults", as for GPT)
SAMPLING = {
    "think": dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0),
    "nothink": dict(temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5),
}


def parse(text, side):
    """-> (code or None, answer_text). Takes the text after the last </think>."""
    ans = text.split("</think>")[-1].strip()
    ids = set(cb.code_ids(side))
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", ans))):
        try:
            c = json.loads(m.group(0)).get("code")
            if c in ids:
                return c, ans
        except Exception:
            pass
    m = re.search(r'"code"\s*:\s*"([^"]+)"', ans)
    if m and m.group(1) in ids:
        return m.group(1), ans
    bare = ans.strip().strip('"[]` ')
    return (bare if bare in ids else None), ans


def build_jobs(a, side, split):
    units = S.load_units(side)
    test, train, fams = S.split_units(units, split, a.pool_n, a.pool_draw)
    if a.limit:
        test = test[:a.limit]
    retr = None
    if a.cond == "knn":
        if a.retriever == "tfidf":
            from retrieval import TfidfRetriever
            retr = TfidfRetriever(train)
        else:
            from retrieval import EmbRetriever
            retr = EmbRetriever(train, a.retriever, side)
    jobs = []
    for u in test:
        shots = retr.topk(u, a.k) if retr else None
        if a.cond == "ft":
            msgs = S.messages(u, side, a.variant)
        else:  # zs / knn: exactly the GPT prompt (developer message -> system role)
            msgs = [{"role": "system", "content": P.developer_message(side)},
                    {"role": "user", "content": P.user_message(u, shots=shots, codes=cb.code_table(side))}]
        jobs.append(dict(u=u, messages=msgs, shots=[s["uid"] for s in shots] if shots else None))
    return jobs, fams, len(train)


def cond_name(a):
    if a.cond == "zs":
        n = "zs"
    elif a.cond == "knn":
        n = f"knn-k{a.k}-{a.retriever}"
    else:
        n = f"ft-{a.variant}"
    if a.pool_n:
        n += f"-pool{a.pool_n}d{a.pool_draw}"
    return n


# ------------------------------------------------------------------ backends
class VLLM:
    def __init__(self, a, lora):
        from vllm import LLM
        self.a = a
        kw = dict(model=a.model, max_model_len=a.max_model_len, enable_prefix_caching=True,
                  gpu_memory_utilization=a.gpu_mem, seed=a.run, limit_mm_per_prompt={"image": 0, "video": 0},
                  tensor_parallel_size=a.tp, max_num_seqs=a.max_num_seqs)
        if lora:
            kw.update(enable_lora=True, max_lora_rank=a.max_lora_rank, max_loras=1)
        self.llm = LLM(**kw)
        self.tok = self.llm.get_tokenizer()
        self.think_end = self.tok.convert_tokens_to_ids("</think>")

    def generate(self, convs, adapter, seeds):
        from vllm import SamplingParams
        lr = None
        if adapter:
            from vllm.lora.request import LoRARequest
            lr = LoRARequest(os.path.basename(adapter.rstrip("/")), abs(hash(adapter)) % 10**6 + 1, adapter)
        sps = [SamplingParams(max_tokens=self.a.max_tokens, seed=s, **SAMPLING[self.a.mode]) for s in seeds]
        outs = self.llm.chat(convs, sampling_params=sps, lora_request=lr, use_tqdm=True,
                             chat_template_kwargs=self.a.template_kwargs)
        res = []
        for o in outs:
            g = o.outputs[0]
            ids = list(g.token_ids)
            n_reason = ids.index(self.think_end) + 1 if self.think_end in ids else (len(ids) if self.a.mode == "think" else 0)
            res.append(dict(text=g.text, finish=g.finish_reason, input_tokens=len(o.prompt_token_ids),
                            output_tokens=len(ids), reasoning_tokens=n_reason))
        return res


class HF:
    """transformers.generate one by one: CPU smoke tests, or (with --hf-4bit) a GPU fallback for the
    fine-tuned adapters that uses exactly the 4-bit base they were trained on."""

    def __init__(self, a, lora):
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        self.a, self.torch = a, torch
        self.tok = AutoTokenizer.from_pretrained(a.model)
        if a.hf_4bit:   # same 4-bit NF4 base as in training (fallback if vLLM cannot serve the adapter)
            from train_qlora import load_model
            self.base = load_model(a.model, True, "cuda")
        else:
            self.base = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.float32)
        self.base.eval()
        self.cur, self.model = None, self.base

    def generate(self, convs, adapter, seeds):
        torch = self.torch
        if adapter != self.cur:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.base, adapter) if adapter else self.base
            self.cur = adapter
        res = []
        for msgs, s in zip(convs, seeds):
            torch.manual_seed(s)
            prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                  **self.a.template_kwargs)
            ids = self.tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.base.device)
            sp = SAMPLING[self.a.mode]
            with torch.no_grad():
                out = self.model.generate(input_ids=ids, max_new_tokens=self.a.max_tokens, do_sample=True,
                                          temperature=sp["temperature"], top_p=sp["top_p"], top_k=sp["top_k"])
            new = out[0, ids.shape[1]:].tolist()
            text = self.tok.decode(new, skip_special_tokens=True)
            res.append(dict(text=text, finish="stop" if self.tok.convert_tokens_to_ids("<|im_end|>") in new else "length",
                            input_tokens=ids.shape[1], output_tokens=len(new), reasoning_tokens=0))
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True, choices=["child", "parent"])
    ap.add_argument("--splits", nargs="+", required=True)                  # fold:N ... | dev
    ap.add_argument("--cond", required=True, choices=["zs", "knn", "ft"])
    ap.add_argument("--variant", default="compact", choices=S.VARIANTS, help="ft prompt variant (must match training)")
    ap.add_argument("--adapter-pattern", default=None,
                    help="ft: e.g. adapters/{side}__{split}__ft-compact__s{run}  ({split} = fold0 style)")
    ap.add_argument("--model", default=os.environ.get("QC_INFER_BASE", "models/Qwen3.8-27B"))
    ap.add_argument("--model-tag", default="qwen3.8-27b")
    ap.add_argument("--mode", default=None, choices=["think", "nothink"],
                    help="default: think for zs/knn (model default), nothink for ft (trained without thinking)")
    ap.add_argument("--effort", default="xhigh", choices=["xhigh", "medium", "low"],
                    help="Qwen3.8 reasoning_effort in thinking mode (model default xhigh)")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--retriever", default="qwen3-emb-0.6b", choices=["tfidf", "qwen3-emb-0.6b"])
    ap.add_argument("--pool-n", type=int, default=0)
    ap.add_argument("--pool-draw", type=int, default=0)
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--retries", type=int, default=1, help="re-ask unparseable answers this many times")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=0, help="0 = 16384 (think) / 64 (nothink)")
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--max-lora-rank", type=int, default=16)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-num-seqs", type=int, default=256,
                    help="concurrent sequences; Qwen3.8's linear-attention state needs one cache block per sequence")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--hf-4bit", action="store_true", help="hf backend: load the bf16 base in 4-bit NF4 on the GPU")
    ap.add_argument("--tag", default="")
    ap.add_argument("--allow-seen", action="store_true",
                    help="diagnostics only: let an adapter code families it was trained on (always tag such runs)")
    a = ap.parse_args()
    assert not a.allow_seen or a.tag, "--allow-seen runs must carry a --tag"
    a.mode = a.mode or ("nothink" if a.cond == "ft" else "think")
    a.max_tokens = a.max_tokens or (16384 if a.mode == "think" else 96)
    a.template_kwargs = {"enable_thinking": a.mode == "think"}
    if a.mode == "think":
        a.template_kwargs["reasoning_effort"] = a.effort
    mode_tag = a.effort if a.mode == "think" else "nothink"
    if a.cond == "ft":
        assert a.adapter_pattern, "--adapter-pattern is required for --cond ft"
    os.makedirs("runs", exist_ok=True)

    engine = (VLLM if a.backend == "vllm" else HF)(a, lora=a.cond == "ft")
    # Build every split first and generate them together in one call: the few very long reasoning traces
    # then overlap with the rest instead of leaving the GPU idle at the end of each fold.
    plan = []
    for split in a.splits:
        side = a.side
        name = f"{side}__{split.replace(':', '')}__{cond_name(a)}__{a.model_tag}__{mode_tag}__r{a.run}{a.tag}"
        if os.path.exists(f"runs/{name}.jsonl"):
            print(f"exists, skipping: {name}"); continue
        adapter = a.adapter_pattern.format(side=side, split=split.replace(":", ""), run=a.run) if a.cond == "ft" else None
        if adapter:
            assert os.path.exists(os.path.join(adapter, "adapter_config.json")), f"missing adapter {adapter}"
        jobs, fams, n_pool = build_jobs(a, side, split)
        ad_fams = None
        if adapter:
            tl = json.load(open(os.path.join(adapter, "train_log.json")))
            # the training data of a fine-tuned run is the adapter's, not this split's complement
            # (holdout adapters are trained on 16 families and code folds 3 and 4 separately)
            ad_fams, n_pool = tl["train_families"], tl["n_train_segments"]
            assert tl["variant"] == a.variant, f"adapter trained with prompt variant {tl['variant']}, not {a.variant}"
            if not a.allow_seen:   # the adapter must never have seen the families it is now asked to code
                leak = set(ad_fams) & {j["u"]["family"] for j in jobs}
                assert not leak, f"adapter {adapter} was trained on test families {leak}"
        plan.append(dict(split=split, name=name, adapter=adapter, jobs=jobs, fams=fams, n_pool=n_pool,
                         ad_fams=ad_fams))
    if not plan:
        return
    groups = {}                                   # one generate call per adapter (zs/knn: a single group)
    for p in plan:
        groups.setdefault(p["adapter"], []).append(p)
    for adapter, ps in groups.items():
        allj = [(p, i) for p in ps for i in range(len(p["jobs"]))]
        t0 = time.time()
        seeds = [a.run * 1_000_003 + k for k in range(len(allj))]
        res = engine.generate([p["jobs"][i]["messages"] for p, i in allj], adapter, seeds)
        attempts = [1] * len(allj)
        for t in range(a.retries):
            bad = [k for k, r in enumerate(res) if parse(r["text"], a.side)[0] is None]
            if not bad:
                break
            again = engine.generate([allj[k][0]["jobs"][allj[k][1]]["messages"] for k in bad], adapter,
                                    [seeds[k] + 7919 * (t + 1) for k in bad])
            for k, r in zip(bad, again):
                for key in ("input_tokens", "output_tokens", "reasoning_tokens"):
                    r[key] += res[k][key]                 # count the tokens of every attempt
                res[k] = r; attempts[k] += 1
        wall = round(time.time() - t0, 1)
        n_all = len(allj)
        for p in ps:
            ks = [k for k, (pp, _) in enumerate(allj) if pp is p]
            write_split(a, p, [res[k] for k in ks], [attempts[k] for k in ks],
                        round(wall * len(ks) / n_all, 1), mode_tag, wall_total=wall, n_batch=n_all)


def write_split(a, p, res, attempts, wall, mode_tag, wall_total, n_batch):
    side, jobs = a.side, p["jobs"]
    tot = dict(input=0, output=0, reasoning=0, parse_fail=0, incomplete=0, retried=sum(x > 1 for x in attempts))
    with open(f"runs/{p['name']}.jsonl", "w") as f:
        for j, r, n_att in zip(jobs, res, attempts):
            code, ans = parse(r["text"], side)
            tot["input"] += r["input_tokens"]; tot["output"] += r["output_tokens"]
            tot["reasoning"] += r["reasoning_tokens"]; tot["parse_fail"] += code is None
            tot["incomplete"] += r["finish"] != "stop"
            u = j["u"]
            f.write(json.dumps(dict(uid=u["uid"], doc=u["doc"], gold=u["gold"], pred=code, reasoning=None,
                                    answer_text=ans[:500], finish=r["finish"], attempts=n_att, shots=j["shots"],
                                    model_version=a.model, adapter=p["adapter"],
                                    usage=dict(input_tokens=r["input_tokens"], output_tokens=r["output_tokens"],
                                               output_tokens_details=dict(reasoning_tokens=r["reasoning_tokens"]))),
                               ensure_ascii=False) + "\n")
    meta = dict(name=p["name"], side=side, split=p["split"], cond=a.cond, cond_name=cond_name(a),
                variant=a.variant if a.cond == "ft" else None,
                k=a.k if a.cond == "knn" else None, retriever=a.retriever if a.cond == "knn" else None,
                model=a.model, model_tag=a.model_tag, adapter=p["adapter"], mode=a.mode,
                effort=a.effort if a.mode == "think" else None, sampling=SAMPLING[a.mode], max_tokens=a.max_tokens,
                run=a.run, retries=a.retries, pool_families=p["fams"], pool_size=p["n_pool"],
                adapter_train_families=p["ad_fams"], n=len(jobs),
                wall_s=wall, wall_s_note="share of one batched generate call over all splits",
                batch_wall_s=wall_total, batch_n=n_batch,
                backend=a.backend, prompt_version=P.PROMPT_VERSION, codebook_version=cb.CODEBOOK_VERSION,
                totals=dict(cost=0.0, **tot))
    json.dump(meta, open(f"runs/{p['name']}.meta.json", "w"), indent=1)
    n = max(1, len(jobs))
    print(json.dumps(dict(name=p["name"], n=len(jobs), batch_wall_s=wall_total, avg_in=tot["input"] // n,
                          avg_out=tot["output"] // n, avg_reason=tot["reasoning"] // n,
                          parse_fail=tot["parse_fail"], incomplete=tot["incomplete"], retried=tot["retried"])),
          flush=True)


if __name__ == "__main__":
    main()
