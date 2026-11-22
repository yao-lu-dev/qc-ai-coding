# qc-ai-coding

AI-assisted deductive qualitative coding — Study 1 (agreement with human consensus coding).
Private research code for the Satellite Babies interview study. **No study data is stored in this repository.**

## Layout

| file | role |
|---|---|
| `codebook.py` | canonical code tables (child 76 / parent 89 operative), MAXQDA → canonical crosswalk, every edit to the docx definitions (`FIXES`) |
| `prep.py` | Level A units from the MAXQDA exports (one unit = one consensus segment, gold = set of codes); preceding interviewer question from the transcripts; family-level 5-fold split (`DEV_FAMILIES` never tested) |
| `prompts.py` | prompt templates (study context + full codebook in a cached developer message; segment in the user message) |
| `retrieval.py` | retrievers for retrieval-augmented few-shot (kNN-ICL) |
| `run_openai.py` | OpenAI Responses API runner: structured output restricted to valid code ids, explicit prompt caching, on-disk response cache |
| `metrics.py` | symmetric agreement metrics: percent agreement, Cohen's κ, Brennan–Prediger κ (MAXQDA), macro positive-specific agreement, AI-only / human-only disagreement, cluster bootstrap CIs |
| `evaluate.py` | metrics for run files |
| `run_open.py` | Level A runner for the open-weight model (Qwen3.8-27B via vLLM): condition 5 zero-shot, condition 2 with Qwen, condition 4 with LoRA adapters; same output format as `run_openai.py` |
| `ft/sft_data.py` | chat-format training examples; prompt variants `full` / `compact` / `none` shared by training and prediction |
| `ft/train_qlora.py` | QLoRA fine-tuning (4-bit NF4 base, LoRA on attention + MLP, loss on the answer only) |
| `ft/phase3.sh` | Phase 3 job runner on the GPU instance (pilot, train, ft, zs, knn) |
| `ft/make_tiny_model.py` | random tiny model with the Qwen3.8 architecture for CPU smoke tests |
| `aws/` | instance lifecycle from the Mac: `launch.sh`, `ctl.sh status/ssh/push/pull/stop/terminate` |
| `remote/` | instance setup (`setup_instance.sh`: two venvs + model download) and the idle guard installed at first boot |

## Reproduce

```bash
pip install -r requirements.txt
# put the MAXQDA exports in data/raw/coded_{child,parent}.xlsx and the transcript folder anywhere
python prep.py --transcripts "/path/to/K99 transcripts (final)"
export OPENAI_API_KEY=...
python run_openai.py --side child --split dev --cond zs --effort medium     # pilot
python evaluate.py runs/child__dev__zs__gpt-6.1-sol__medium__r0.jsonl
```

## Phase 3 on AWS (fine-tuning, open-weight model)

```bash
# on the Mac (AWS CLI configured as IAM user qc-finetune, region us-east-1)
bash aws/launch.sh                  # g6e.xlarge (1x L40S 48 GB), stops itself after 30 idle minutes
bash aws/ctl.sh push                # code + data/ (segments, folds, codebook examples, embeddings)
bash aws/ctl.sh ssh 'cd qc-ai-coding && nohup bash remote/setup_instance.sh > logs/setup.log 2>&1 &'
bash aws/ctl.sh ssh 'cd qc-ai-coding && nohup bash ft/phase3.sh pilot > logs/pilot.log 2>&1 &'
bash aws/ctl.sh ssh 'tail -n 20 qc-ai-coding/logs/pilot.log'
bash aws/ctl.sh pull                # runs/, adapters/, logs/ back to the Mac
bash aws/ctl.sh stop
```
