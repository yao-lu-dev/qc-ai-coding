"""Phase 2 open-weight embeddings for every Level A unit (used by the condition 2 retriever and
the condition 3 baseline).

  python embed.py --model Qwen/Qwen3-Embedding-0.6B
-> data/emb/<slug>_<side>.npz  (uids, L2-normalised float32 vectors)

All units are encoded the same way (no query instruction): retrieval here is symmetric
segment-to-segment similarity. Text = preceding interviewer question + segment (retrieval.rep).
"""
import argparse, json, os, time
import numpy as np
from retrieval import rep

SLUGS = {"Qwen/Qwen3-Embedding-0.6B": "qwen3-emb-0.6b"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--dtype", default="float32", help="float32 | bfloat16 (newer sentence-transformers default to the "
                    "checkpoint's bf16)")
    ap.add_argument("--sides", nargs="+", default=["child", "parent"])
    ap.add_argument("--tag", default="", help="suffix for the output file name (comparisons)")
    a = ap.parse_args()
    from sentence_transformers import SentenceTransformer
    import torch
    torch.set_num_threads(int(os.environ.get("QC_THREADS", os.cpu_count() or 2)))
    m = SentenceTransformer(a.model, device="cpu", model_kwargs={"dtype": getattr(torch, a.dtype)})
    m.max_seq_length = a.max_len
    os.makedirs("data/emb", exist_ok=True)
    slug = SLUGS.get(a.model, a.model.split("/")[-1].lower())
    for side in a.sides:
        units = [json.loads(l) for l in open(f"data/segments_{side}.jsonl")]
        texts = [rep(u) for u in units]
        order = np.argsort([len(t) for t in texts])  # length-sorted batches are much faster on CPU
        t0 = time.time()
        vecs = m.encode([texts[i] for i in order], batch_size=a.batch, normalize_embeddings=True,
                        show_progress_bar=False, convert_to_numpy=True)
        out = np.zeros_like(vecs)
        out[order] = vecs
        np.savez(f"data/emb/{slug}{a.tag}_{side}.npz", uids=np.array([u["uid"] for u in units]), X=out.astype(np.float32),
                 model=a.model, max_len=a.max_len)
        print(side, out.shape, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
