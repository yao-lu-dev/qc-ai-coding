"""A randomly initialised, tiny model with the exact Qwen3.8-27B architecture (qwen3_5: hybrid Gated-DeltaNet /
gated attention layers, vision tower, same tokenizer and chat template) for CPU smoke tests of the pipeline.

  python ft/make_tiny_model.py --src <dir with Qwen3.8-27B config + tokenizer files> --out models/tiny-qwen3_5
"""
import argparse
import json
import os
import shutil

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="models/tiny-qwen3_5")
    a = ap.parse_args()
    from transformers import AutoConfig, AutoModelForImageTextToText
    cfg = json.load(open(os.path.join(a.src, "config.json")))
    t = cfg["text_config"]
    t.update(hidden_size=128, intermediate_size=256, num_hidden_layers=4, num_attention_heads=4,
             num_key_value_heads=2, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4,
             linear_key_head_dim=32, linear_value_head_dim=32, layer_types=["linear_attention"] * 3 + ["full_attention"],
             mtp_num_hidden_layers=0)
    v = cfg.get("vision_config", {})
    for k, val in dict(depth=1, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=128).items():
        if k in v:
            v[k] = val
    if "deepstack_visual_indexes" in v:
        v["deepstack_visual_indexes"] = []
    os.makedirs(a.out, exist_ok=True)
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    conf = AutoConfig.from_pretrained(a.out)
    torch.manual_seed(0)
    model = AutoModelForImageTextToText.from_config(conf, dtype=torch.float32)
    model.save_pretrained(a.out)
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja",
              "generation_config.json", "preprocessor_config.json", "video_preprocessor_config.json"):
        p = os.path.join(a.src, f)
        if os.path.exists(p):
            shutil.copy(p, a.out)
    n = sum(p.numel() for p in model.parameters())
    print(f"tiny model: {n:,} params -> {a.out}")
    for name, _ in model.named_modules():
        if name.endswith(("layers.0.linear_attn", "layers.3.self_attn")):
            print(" ", name, [c for c, _ in _.named_children()])


if __name__ == "__main__":
    main()
