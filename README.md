<div align="center">

# Can AI Code Qualitative Interviews Like a Research Team?

**An evidence-based guide to using today's mainstream AI approaches for codebook-based coding of interview data in psychology**

![Study 1](https://img.shields.io/badge/Study%201-complete-2ea44f)
![Study 2](https://img.shields.io/badge/Study%202-blind%20expert%20review%20under%20way-f2a600)
![SRCD](https://img.shields.io/badge/SRCD-poster%20accepted-257de0)
![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![Participant data](https://img.shields.io/badge/participant%20data-never%20stored%20here-lightgrey)

</div>

---

## The problem

Qualitative interviews are a core research method in psychology, public health, nursing, education and social work. They capture what surveys cannot: how people actually experience illness, migration, family separation or school. The slowest part of this research is **coding**. Trained coders read every transcript, assign each passage a code from the study's codebook, then meet to resolve every disagreement. A mid-sized study easily produces thousands of coded passages, and double-coding them takes a research team weeks to months.

Researchers are already pasting their codebooks into AI chatbots, but they have little evidence on which approach to use, how much hand-coding is still needed, or when the output can be trusted. Most published evaluations test one model on short texts with a small codebook.

**This project tests the mainstream AI approaches side by side on real, long research interviews coded with large professional codebooks. The result is practical, reproducible guidance that any research team can follow.**

## At a glance

| | |
|---|---|
| **44 interviews · 22 families** | Real interviews from the *Satellite Babies* study of Chinese immigrant families who experienced early parent–child separation and reunification |
| **2,903 coded passages** | Human consensus coding: two independent coders plus adjudication |
| **165 codes in 2 codebooks** | 76 child codes and 89 parent codes, far larger than the codebooks in most prior AI evaluations |
| **7 configurations compared** | Frontier AI and locally run open-weight AI, each with and without retrieved coded examples; fine-tuning; two classic machine-learning baselines |
| **~$3 per full pass** | Coding all 2,328 test passages once with a frontier model and the codebook (about $8 with retrieved examples) |
| **2 hand-coded interviews** | Enough to get nearly all of the benefit of showing the AI coded examples |

## How the study works

```mermaid
flowchart LR
    A["Interview transcripts<br/>+ study codebook"] --> B{"AI approaches"}
    B --> B1["Codebook only<br/>(zero-shot)"]
    B --> B2["Codebook + similar<br/>coded examples"]
    B --> B3["Model fine-tuned on<br/>the team's coding"]
    B --> B4["Classic machine<br/>learning baselines"]
    B1 & B2 & B3 & B4 --> C["Study 1<br/>Agreement with human<br/>consensus coding"]
    C --> D["Study 2<br/>Blind expert review of<br/>every disagreement"]
    D --> E["Practical guidance<br/>for research teams"]
```

- **AI is treated as one more coder, not as an answer key.** A disagreement with the human team does not automatically mean the AI is wrong. Study 2 asks independent reviewers, who do not know which code came from where, to judge which one fits the codebook better.
- **Strict separation of development and test data.** Interviews were split by family. The four families that supplied the codebook's example quotes were used only for development, never for testing, and no result is reported on the families used to choose its settings.
- **Realistic settings.** Models are used the way a typical researcher would use them, with standard settings and the codebook as written, so the results transfer to other labs.

## Approaches compared

| Approach | What the researcher provides | Who it is for |
|---|---|---|
| **Frontier model, codebook only** (GPT-6.1) | Codebook | Any team; no coding needed up front |
| **Frontier model + retrieved examples** | Codebook + a few hand-coded interviews | Teams that have already coded a little |
| **Open-weight model** (Qwen3.8-27B), with or without examples | Codebook (+ examples) | Teams whose data cannot leave their institution |
| **Fine-tuned open-weight model** | Codebook + many hand-coded interviews | High-volume, local, low-latency coding |
| **Classic machine learning** (word counts or embeddings + classifier) | Many hand-coded interviews | Reference point: no large language model |

## Key findings (Study 1)

<p align="center"><img src="docs/figures/agreement_by_approach.svg" alt="Agreement with consensus codes by approach, child and parent interviews" width="900"></p>

1. **Modern AI agrees with the research team on roughly 7 in 10 passages** (68–74%), with codebooks of 76 and 89 codes, where agreeing by chance is only 1–2%. Repeated runs of the frontier model chose the same code for 96–98% of passages.
2. **AI reads definitions; classic machine learning cannot.** On rarely used codes (fewer than 15 uses), the frontier model kept 73% (child) and 50% (parent) agreement, while the best classic baseline fell to 48% and 14%. The larger and more detailed the codebook, the bigger the advantage of AI.
3. **Showing the AI a few coded examples helps, and two coded interviews are enough.** Retrieved examples raised parent-interview agreement by 3 percentage points (better on 16 of 18 interviews, p < .001). Nearly all of the gain was already there with only two hand-coded families in the pool:

<p align="center"><img src="docs/figures/data_efficiency.svg" alt="Agreement as the number of hand-coded families grows" width="900"></p>

4. **A freely available open-weight model, run locally, comes within 1–2 points of the frontier model.** Labs bound by IRB or HIPAA rules that keep data on site can still use AI coding.
5. **Fine-tuning made the local model fast but did not raise agreement.** After training on the team's own coding from 16 families, the open-weight model matched the frontier model's codebook-only agreement on 6 held-out families. It coded 767 passages in about one minute of GPU time, but it did not beat the simpler retrieved-examples approach:

| Same 6 held-out families | Child (294) | Parent (473) |
|---|---|---|
| Fine-tuned open-weight model | 71.8% | 67.9% |
| Frontier model, codebook only | 71.2% | 68.4% |
| Frontier model + retrieved examples | 72.0% | 70.9% |
| Open-weight model, codebook only | 69.4% | 67.2% |
| Open-weight model + retrieved examples | 72.1% | 67.2% |

<sub>Single training run; none of the differences between fine-tuning and the other approaches are statistically significant.</sub>

> [!NOTE]
> **Agreement is not the same as accuracy.** Human consensus coding contains its own gaps and inconsistencies: AI agreement varied by up to 10 points depending on which human coder had coded a transcript. Study 2 therefore gives the AI–human disagreements (665 items) to blinded expert reviewers, who judge which code fits the codebook better.

## Practical guidance for research teams

| Your situation | Recommended approach |
|---|---|
| You have a codebook but nothing coded yet | Frontier model with the full codebook. Agreement is within about 3 points of the best approach. |
| You have hand-coded about two interviews | Add retrieved coded examples. This gives the highest agreement, especially for parent interviews. |
| Your data cannot leave your institution | Run an open-weight model locally; expect agreement 1–2 points lower. |
| You need to code very large volumes locally | Consider fine-tuning for speed, not for higher agreement. |
| Your codebook has many rarely used codes | Use the codebook-only approach for those codes and route them to human review. |

## Why it matters

- **More research per research dollar.** Coding is the most labor-intensive step in qualitative and mixed-methods studies across the behavioral and health sciences, including much federally funded work. Coding at a few dollars per pass lets teams analyze larger samples and act on findings sooner.
- **Open to every lab, not only the best-resourced ones.** The guidance requires no AI expertise, and the open-weight route needs no paid service. Small labs, teaching institutions and student projects can adopt it.
- **Privacy-preserving by design.** Sensitive interviews in mental health, health care and child development can be coded on the lab's own hardware.
- **Trustworthy and reproducible.** All prompts, code and evaluation scripts are versioned here. The evaluation treats AI as a coder whose work is checked, not as an oracle.
- **Grounded in a population that matters.** The testbed is research on immigrant families and children's well-being after early separation from parents, the kind of evidence schools, clinicians and policymakers need and that is slow to produce by hand.

## Status and roadmap

- [x] Data preparation, codebook finalization with the study team, leakage-safe splits
- [x] Frontier model: codebook only and with retrieved examples (3 runs each)
- [x] Classic machine-learning baselines and hand-coding requirement curves
- [x] Open-weight model: codebook only and with retrieved examples
- [x] Fine-tuning of the open-weight model (16 training families, 6 held-out families)
- [x] Conference poster accepted at the Society for Research in Child Development (SRCD)
- [ ] Study 2: blinded expert review of AI–human disagreements (under way)
- [ ] Manuscript for a research-methods journal (planned target: *Behavior Research Methods*)
- [ ] Public release with step-by-step instructions for applying the pipeline to your own codebook

## Team

| | Role |
|---|---|
| **Yao Lu** | AI study design and implementation: all AI experiments, evaluation framework, fine-tuning and analysis |
| **Prof. Shaobing Su** | Principal investigator of the *Satellite Babies* study; codebooks and human consensus coding; leads Study 2 |
| **Su lab research team** | Human coding; codebook review; psychological interpretation |

## Data availability

**No interview transcripts, coded passages or model outputs that quote participants are stored in this repository.** These remain with the study team. The repository contains code, prompts, the canonical code tables and codebook definitions used in the prompts, and aggregate results (`results/*.json`) from which every number above can be recomputed. The figures are generated by `tools/make_readme_figures.py`.

---

<details>
<summary><b>Repository guide</b></summary>

| file | role |
|---|---|
| `codebook.py` | canonical code tables (child 76 / parent 89 operative), MAXQDA → canonical crosswalk, every edit to the docx definitions (`FIXES`) |
| `codebook_v1.json`, `tools/extract_codebook_v1.py`, `tools/build_codebook_v1.py` | finalized codebook V1 (definitions used verbatim in every prompt) |
| `prep.py` | Level A units from the MAXQDA exports (one unit = one consensus segment, gold = set of codes); preceding interviewer question from the transcripts; family-level 5-fold split (`DEV_FAMILIES` never tested) |
| `prompts.py` | frozen prompt templates (study context + full codebook in a cached developer message; segment in the user message) |
| `retrieval.py` | retrievers for retrieval-augmented few-shot (kNN in-context learning) |
| `run_openai.py`, `batch.py` | OpenAI Responses API runner: structured output restricted to valid code ids, explicit prompt caching, on-disk response cache |
| `baseline.py` | supervised baselines (TF-IDF / embedding + logistic regression) and data-efficiency curves |
| `metrics.py`, `evaluate.py`, `summarize.py`, `compare.py`, `breakdown.py`, `curve_report.py` | symmetric agreement metrics (percent agreement, Cohen's κ, Brennan–Prediger κ as in MAXQDA, macro positive-specific agreement, AI-only / human-only disagreement), cluster-bootstrap CIs, paired per-transcript permutation tests |
| `export_review.py` | Study 2 blinded review packet (randomized A/B order, source-free) |
| `run_open.py` | runner for the open-weight model (Qwen3.8-27B via vLLM): codebook only, retrieved examples, LoRA adapters |
| `ft/sft_data.py`, `ft/train_qlora.py` | fine-tuning data (same prompt as prediction) and QLoRA training (4-bit base, LoRA on attention + MLP, loss on the answer only); leakage guards on both ends |
| `ft/phase3.sh` | GPU job runner (training, prediction, held-out evaluation) |
| `runpod/`, `remote/` | cloud GPU lifecycle via `runpodctl`, idle auto-stop |
| `tools/qwen_vs_gpt.py`, `tools/holdout_compare.py`, `tools/check_retrieval.py` | model comparisons and data-integrity checks |
| `results/` | aggregate results of every phase (no participant text) |

</details>

<details>
<summary><b>Reproduce</b></summary>

```bash
pip install -r requirements.txt
# MAXQDA exports in data/raw/coded_{child,parent}.xlsx; transcript folder anywhere
python prep.py --transcripts "/path/to/transcripts"
export OPENAI_API_KEY=...
python run_openai.py --side child --split dev --cond zs --effort medium     # pilot on development families
python evaluate.py runs/child__dev__zs__gpt-6.1-sol__medium__r0.jsonl
```

Open-weight model and fine-tuning on one rented GPU (H100 NVL 94 GB; code, data, environments and models on a network volume):

```bash
bash runpod/launch.sh                                   # volume + pod, idle guard
bash runpod/ctl.sh push                                 # code + prepared data
bash runpod/ctl.sh ssh 'cd /workspace/qc-ai-coding && nohup bash remote/setup_instance.sh > logs/setup.log 2>&1 &'
bash runpod/ctl.sh ssh 'cd /workspace/qc-ai-coding && nohup bash ft/phase3.sh holdout 0 > logs/holdout_s0.log 2>&1 &'
bash runpod/ctl.sh pull                                 # predictions, logs, adapter configs
bash runpod/ctl.sh delete                               # the volume keeps everything
python tools/holdout_compare.py                         # fine-tuned model vs the other approaches
```

</details>
