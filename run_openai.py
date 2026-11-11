"""Level A runner for OpenAI models (Responses API, structured output, explicit prompt caching).

Examples
  python run_openai.py --side child --split dev --cond zs --effort low --limit 20
  python run_openai.py --side child --split fold:0 --cond knn --k 8 --retriever tfidf --run 0

Every API response is cached on disk (cache/oai/<hash>.json), so re-running is free and exact.
Predictions -> runs/<name>.jsonl ; run metadata -> runs/<name>.meta.json
"""
import argparse, hashlib, json, os, sys, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import codebook as cb
import prompts as P
from prep import DEV_FAMILIES

PRICES = {  # USD per 1M tokens: input, cached read, cache write, output (developers.openai.com, 2026-10-18)
    "gpt-6.1-sol": (2.00, 0.10, 2.50, 10.00),
    "gpt-6-astra": (10.00, 1.00, 12.50, 50.00),
    "gpt-6-luna": (0.10, 0.01, 0.125, 0.50),
}

CACHE = "cache/oai"


def load_units(side):
    return [json.loads(l) for l in open(f"data/segments_{side}.jsonl")]


def split_units(units, split):
    folds = json.load(open("data/folds.json"))["folds"]
    if split == "dev":
        test = [u for u in units if u["family"] in DEV_FAMILIES]
        pool = [u for u in units if u["family"] not in DEV_FAMILIES]
    elif split.startswith("fold:"):
        fams = set(folds[int(split.split(":")[1])])
        test = [u for u in units if u["family"] in fams]
        pool = [u for u in units if u["family"] not in fams]
    else:
        raise ValueError(split)
    return test, pool


def get_client():
    from openai import OpenAI
    key = os.environ.get("OPENAI_API_KEY")
    if not key and os.path.exists(os.path.expanduser("~/.openai_key")):
        key = open(os.path.expanduser("~/.openai_key")).read().strip()
    if not key:
        sys.exit("No OpenAI key: set OPENAI_API_KEY or write it to ~/.openai_key")
    return OpenAI(api_key=key, max_retries=0, timeout=180)


def build_request(model, effort, dev_msg, user_msg, sch, max_out):
    return dict(
        model=model,
        reasoning={"effort": effort},
        input=[
            {"role": "developer", "content": [
                {"type": "input_text", "text": dev_msg, "prompt_cache_breakpoint": {"mode": "explicit"}}]},
            {"role": "user", "content": [{"type": "input_text", "text": user_msg}]},
        ],
        text={"format": {"type": "json_schema", "name": "code_assignment", "schema": sch, "strict": True}},
        max_output_tokens=max_out,
        extra_body={"prompt_cache_options": {"mode": "explicit", "ttl": "30m"}},
        store=False,
    )


def call(client, req, run_idx, lock=None):
    body = {k: v for k, v in req.items()}
    key = hashlib.sha256((json.dumps(body, sort_keys=True) + f"|run={run_idx}").encode()).hexdigest()[:32]
    path = os.path.join(CACHE, key + ".json")
    if os.path.exists(path):
        return json.load(open(path)), True
    delay, last = 2.0, None
    for attempt in range(20):
        try:
            r = client.responses.create(**body)
            d = r.model_dump()
            out = dict(id=d.get("id"), model=d.get("model"), status=d.get("status"),
                       output_text=r.output_text, usage=d.get("usage"),
                       incomplete=d.get("incomplete_details"), ts=time.time())
            with open(path, "w") as f:
                json.dump(out, f)
            return out, False
        except Exception as e:  # rate limits / transient errors
            msg = str(e)
            last = f"{type(e).__name__}: {msg[:300]}"
            if "insufficient_quota" in msg:
                raise RuntimeError("OpenAI account out of credit (insufficient_quota): " + msg[:300])
            if any(s in msg for s in ("400", "invalid_request", "401", "403", "404")) and "rate" not in msg.lower():
                raise
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise RuntimeError("too many retries; last error: " + str(last))


def parse(text, side):
    try:
        d = json.loads(text)
        c = d.get("code")
        return c if c in set(cb.code_ids(side)) else None, d
    except Exception:
        return None, None


def cost(usage, model):
    if not usage or model not in PRICES:
        return 0.0
    pin, pcache, pwrite, pout = PRICES[model]
    it = usage.get("input_tokens", 0)
    det = usage.get("input_tokens_details") or {}
    cached = det.get("cached_tokens", 0) or 0
    write = det.get("cache_write_tokens", 0) or 0
    unc = max(0, it - cached - write)
    return (unc * pin + cached * pcache + write * pwrite + usage.get("output_tokens", 0) * pout) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True, choices=["child", "parent"])
    ap.add_argument("--split", required=True)                     # dev | fold:N
    ap.add_argument("--cond", default="zs", choices=["zs", "cot", "knn"])  # cot = ablation 1b
    ap.add_argument("--model", default="gpt-6.1-sol")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--retriever", default="tfidf", choices=["tfidf", "qwen3-emb-0.6b"])
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max_out", type=int, default=4000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--pool-n", type=int, default=0,
                    help="data-efficiency: retrieve only from the first N training families of the saved draw")
    ap.add_argument("--pool-draw", type=int, default=0)
    a = ap.parse_args()

    os.makedirs(CACHE, exist_ok=True); os.makedirs("runs", exist_ok=True)
    units = load_units(a.side)
    test, pool = split_units(units, a.split)
    pool_fams = None
    if a.pool_n:
        assert a.cond == "knn" and a.split.startswith("fold:"), "--pool-n is for knn on a test fold"
        order = json.load(open("results/data_efficiency_draws.json"))["orders"][int(a.split.split(":")[1])][a.pool_draw]
        pool_fams = order[:a.pool_n]
        pool = [u for u in pool if u["family"] in set(pool_fams)]
        assert len({u["family"] for u in pool}) == a.pool_n
    if a.limit:
        test = test[:a.limit]
    client = get_client()

    cot = a.cond == "cot"
    dev_msg = P.developer_message(a.side, cot=cot)
    sch = P.schema(a.side, cot=cot)
    codes = cb.code_table(a.side)
    retr = None
    if a.cond == "knn":
        if a.retriever == "tfidf":
            from retrieval import TfidfRetriever
            retr = TfidfRetriever(pool)
        else:
            from retrieval import EmbRetriever
            retr = EmbRetriever(pool, a.retriever, a.side)

    cond_name = a.cond + (f"-k{a.k}-{a.retriever}" if a.cond == "knn" else "")
    if a.pool_n:
        cond_name += f"-pool{a.pool_n}d{a.pool_draw}"
    name = f"{a.side}__{a.split.replace(':', '')}__{cond_name}__{a.model}__{a.effort}__r{a.run}{a.tag}"

    jobs = []
    for u in test:
        shots = retr.topk(u, a.k) if retr else None
        umsg = P.user_message(u, shots=shots, codes=codes)
        jobs.append((u, build_request(a.model, a.effort, dev_msg, umsg, sch, a.max_out),
                     [s["uid"] for s in shots] if shots else None))

    results, n_cached, t0 = {}, 0, time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        # warm the cache with the first request so the rest read the developer prefix
        first = jobs[0]
        r0, c0 = call(client, first[1], a.run)
        results[first[0]["uid"]] = (r0, first[2]); n_cached += c0
        futs = {ex.submit(call, client, req, a.run): (u, sh) for u, req, sh in jobs[1:]}
        for i, f in enumerate(as_completed(futs), 1):
            u, sh = futs[f]
            r, c = f.result()
            results[u["uid"]] = (r, sh); n_cached += c
            if i % 50 == 0:
                print(f"  {i+1}/{len(jobs)}  {time.time()-t0:.0f}s", flush=True)

    tot = dict(cost=0.0, input=0, cached=0, write=0, output=0, reasoning=0, parse_fail=0, incomplete=0)
    with open(f"runs/{name}.jsonl", "w") as f:
        for u in test:
            r, sh = results[u["uid"]]
            code, obj = parse(r.get("output_text") or "", a.side)
            us = r.get("usage") or {}
            det, odet = us.get("input_tokens_details") or {}, us.get("output_tokens_details") or {}
            tot["cost"] += cost(us, a.model)
            tot["input"] += us.get("input_tokens", 0); tot["cached"] += det.get("cached_tokens", 0) or 0
            tot["write"] += det.get("cache_write_tokens", 0) or 0; tot["output"] += us.get("output_tokens", 0)
            tot["reasoning"] += odet.get("reasoning_tokens", 0) or 0
            tot["parse_fail"] += code is None; tot["incomplete"] += r.get("status") != "completed"
            f.write(json.dumps(dict(uid=u["uid"], doc=u["doc"], gold=u["gold"], pred=code,
                                    reasoning=(obj or {}).get("reasoning"), shots=sh,
                                    model_version=r.get("model"), usage=us), ensure_ascii=False) + "\n")
    meta = dict(name=name, side=a.side, split=a.split, cond=a.cond, k=a.k if retr else None,
                retriever=a.retriever if retr else None, model=a.model, effort=a.effort, run=a.run,
                pool_families=pool_fams, pool_size=len(pool) if retr else None,
                n=len(test), from_cache=n_cached, wall_s=round(time.time() - t0, 1),
                prompt_version=P.PROMPT_VERSION, codebook_version=cb.CODEBOOK_VERSION, totals=tot,
                model_versions=sorted({(results[u['uid']][0].get('model') or '') for u in test}))
    json.dump(meta, open(f"runs/{name}.meta.json", "w"), indent=1)
    n = len(test)
    print(json.dumps(dict(name=name, n=n, cost_usd=round(tot["cost"], 3),
                          cache_hit=round(tot["cached"] / max(1, tot["input"]), 3),
                          avg_in=tot["input"] // n, avg_out=tot["output"] // n, avg_reason=tot["reasoning"] // n,
                          parse_fail=tot["parse_fail"], incomplete=tot["incomplete"],
                          wall_s=meta["wall_s"]), indent=None))


if __name__ == "__main__":
    main()
