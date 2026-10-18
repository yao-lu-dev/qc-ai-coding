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

## Reproduce

```bash
pip install -r requirements.txt
# put the MAXQDA exports in data/raw/coded_{child,parent}.xlsx and the transcript folder anywhere
python prep.py --transcripts "/path/to/K99 transcripts (final)"
export OPENAI_API_KEY=...
python run_openai.py --side child --split dev --cond zs --effort medium     # pilot
python evaluate.py runs/child__dev__zs__gpt-6.1-sol__medium__r0.jsonl
```
