# mama health Case Study: LLM Extraction from Patient Interviews

> **Passed.** This solution passed the case study round of mama health's NLP / AI Engineer interview process.

**Company:** mama health · **Role:** NLP / AI Engineer · **Stage:** Take home challenge · **When:** July 2026

> **For the four business answers and the full analysis, read [analysis.pdf](analysis.pdf)** (the rendered notebook, with charts). This README covers how to run it and how it is built.

Turning 50 messy patient interviews into trustworthy structured data, answering PharmaCorp's four questions, and turning the answers into a recommendation.

The brief: a pharma company ("PharmaCorp") is preparing to launch a new biologic for Crohn's disease and wants to understand the treatment landscape, especially patients not yet on a biologic. The task is to build an LLM based extraction pipeline over 50 synthetic, deliberately messy interview transcripts, some cut off mid journey, with quality and uncertainty signals rich enough that an analyst can trust the output, and then to answer four business questions with it.

> The original assignment document and the raw interview transcripts (`data/interviews.json`) belong to the company and are not included in this repository. Everything produced from them is: the extracted records, the hand labelled golden set, the model comparison and the full analysis. No API keys are stored here; the pipeline reads its key from a local `.env` file that git ignores.

The analysis lives in the notebook **[analysis.ipynb](analysis.ipynb)**; [analysis.pdf](analysis.pdf) is its rendered export with the charts.

## The four business answers (short version)

1. **How many are on a biologic?** 74 percent (37 of 50), or a 74 to 76 percent range once the one churned patient is counted as unknown rather than a definite no. Another 24 percent have discussed one but not started, and that group is the real opportunity. Humira leads the market they would enter.
2. **Why are the others not on one?** Fairly even across insurance and access, cost, doctor's choice, and patient fear. Each needs a different lever: cost and insurance through market access (copay assistance, patient assistance programs, and payer support), doctor timing through medical education, and fear through peer experience. The fear lever is the one this analysis points at, because it is where a patient community like mama health specifically helps.
3. **What is tried before a biologic?** The classic step up ladder: anti inflammatories, then steroids, then immunomodulators. Almost everyone has at least discussed a biologic (98 percent), but only 74 percent started.
4. **How long is the referral path?** Typically 2 steps, a first doctor (often an ER) then a gastroenterologist, counting only the path to a biologic prescriber (specialists seen for other conditions are dropped) and only over the patients who describe a full path.

All numbers are reported with ranges or caveats where the data is thin, and the notebook backs each one with a chart and a direct quote from the transcript.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "GEMINI_API_KEY=your_key_here" > .env
```

**Please read analysis.pdf directly.** The extraction is already saved in `output/records.json`, so you can also open the analysis without any API calls:

```bash
jupyter notebook analysis.ipynb
```

To regenerate the structured data from scratch (this is the only step that calls the LLM):

```bash
python src/pipeline.py        # reads data/interviews.json (not included), writes output/records.json
```

The pipeline is resumable. It skips patients already in `output/records.json` and writes any failures to `output/failures.json` instead of stopping.

### Local open-source model (bonus)

The model comparison also includes a fully local open-source model, Qwen2.5-7B-Instruct (4-bit quantized, ~4.7 GB), served by [Ollama](https://ollama.com) on a laptop GPU (RTX 4060, 8 GB VRAM) and swapped in through the same `litellm` call as the hosted models — only the model string changes:

```bash
ollama pull qwen2.5:7b
python src/compare_models.py   # runs the hosted models plus ollama_chat/qwen2.5:7b
```

Per-model outputs and the accuracy/latency summary land in `output/model_comparison/` either way; no code changes are needed to add or remove a model beyond editing the `MODELS` list.

**Results.** The local model completed all 50 extractions as valid JSON (structured output via Ollama's JSON-schema mode; one transient failure recovered on resume) at roughly 65 seconds per patient on the GPU, versus about 2 to 36 seconds for the hosted models, and at no API cost. The format was never the issue; the fields that need judgment were. On the 10 golden patients it scores 6/10 on biologic status, journey status, and barrier, and 0/10 on `biologic_status_field`, where it never once answers `extracted` across the 50 patients (labeling everyone `not_mentioned` or `truncated`). That field is a harder call than the others, since it asks the model to judge how it knows the status rather than read a fact off the page. The mistake moves the headline number to 56% on a biologic instead of the 74% the hosted models agree on, mostly by shifting on-biologic patients into `discussed_not_started`. Treatment extraction holds up much better (precision 0.96, recall 0.84), and the drug dictionary did its job under the weaker model: Qwen copies whole sentences into `raw_mention` (149 of 178) yet token matching still maps 93% of them to the right drug, so the drug-class layer stays intact. In short, a 7B local model is a reasonable option for the mechanical parts of this pipeline and for keeping data on the machine, but not a substitute on the fields that need judgment.

## Pipeline design

**One structured LLM call per patient.** The transcripts are short, so a single call fills the whole schema. The prompt separates the three kinds of "missing" and is asked to copy evidence quotes verbatim. Temperature is 0 and the model is pinned to a GA version for reproducibility.

**The schema is the core decision** (`src/schema.py`). Fields with a small, known set of answers are enums, so the output is countable and a bad value is rejected at validation rather than becoming silent bad data. Open ended fields like evidence quotes stay free text. Treatments are structured objects (name, type, outcome, why stopped, quote), not flat columns. Most importantly, "not on a biologic" is split into three states, never mentioned, said no, and interview cut off, because those mean very different things for the analysis.

**LLM interprets, deterministic code decides.** A guiding principle was to push everything that does not need judgement out of the LLM and into rules, for reproducibility and auditability. So the model only extracts the raw drug name as the patient said it; a dictionary (`src/drug_dictionary.py`, `data/drug_dict.json`) maps it to a canonical name and type, which is what "is this patient on a biologic" ultimately rests on. Beyond drug class, several things are handled deterministically rather than asked of the model: the competitive landscape (which biologic each patient is on, read from their treatment list), all counts and percentages, the referral length (counting only the path to a biologic prescriber, after dropping specialists seen for other conditions such as an endocrinologist for diabetes), pinning `patient_id` to the source instead of the model's copy, and a consistency rule that corrects the biologic status when the interview was truncated (see limitations). The LLM never does arithmetic or classification that a lookup can do.

I tested how much this actually increases accuracy (`src/ablate_dictionary.py`). On this clean data the dictionary adds almost no accuracy, because even a weak model classifies known drug names correctly. Its value is not a boost but a guardrail: the classification is deterministic and identical no matter which model runs, and it recovers messy names (typos, "high dose prednisone") that exact matching would miss. So the deterministic layer earns its place on reproducibility and robustness, not on raw accuracy here, and I would rather state that honestly than overclaim it.

**Error handling.** Malformed JSON, schema validation failures, empty responses, and rate limits are caught with retries; anything that still fails is recorded in `output/failures.json`. During development the free tier dropped to 20 requests per day per model, so the pipeline was built to resume and to make the model swappable.

## Evaluation

I hand labeled 10 transcripts on the key fields (`data/golden.json`), reading each one before looking at the model output to avoid anchoring, and deliberately over sampling gray and adversarial cases. The scoring script is `src/eval.py`.

The golden set is what surfaced the pipeline's one systematic error: when an interview cuts off before biologics come up, the model guesses "not on a biologic" instead of admitting it does not know. I correct that deterministically (see the churn section), after which biologic status and journey status match my labels on all 10.

As a second, label free check I ran the same pipeline through four different models (`src/compare_models.py`), plus a local open-source model as a bonus (reported in the local-model section above; it is kept out of the agreement check because its accuracy is far below the hosted models and would only add noise to the vote). The biologic number stays about 74 percent for all of them, and no model disagrees on whether a patient is on a biologic (they split only on one churned patient's not-on sub-label, unknown versus not on a biologic), so that answer is trustworthy across the whole set. The churn count, by contrast, swings from 3 to 32 across models, which flags it as the least reliable answer. (The dictionary ablation described in the pipeline section is a third check, on the deterministic layer rather than the model.)

**Which of the four answers to trust.** Combining these checks, and reading trust against the churn distribution:

| Answer | Trust | Why |
|---|---|---|
| Percent on a biologic | High | Golden set and four models agree, every count has a quote |
| Treatments before a biologic | High | Same deterministic drug classification |
| Reasons not on a biologic | Medium | The barrier categories are fuzzy and patients cite several |
| Referral length | Medium | A quarter of patients describe no full path |
| How many churned | Low | A subjective call the models disagree on (3 to 32) |

The pattern is not accidental: the least reliable answers are exactly the ones that lean on the patients whose interviews cut off, which is the churn effect described below.

## Churn and limitations

**Separating the three kinds of "missing".** The brief asks to keep apart "biologic not mentioned", "discussed and rejected", and "churned before reaching that point". The schema does this with a dedicated field, `biologic_status_field`, whose values map to exactly those three states (not_mentioned, explicitly_denied, truncated). This is necessary because `biologic_status` alone cannot separate them: both "not mentioned" and "churned before reaching" collapse to `unknown`, and only the second field tells them apart.

The model under-used this field. For P047 the interview cuts off before biologics come up, so the answer is `unknown`, but the model gave a confident `not_on_biologic` while leaving the field as `not_mentioned`. It had already flagged the same patient's `journey_status` as truncated, so it detected the churn but did not connect it to the biologic answer.

I fixed this with a deterministic consistency rule in `normalize_record`: when a "not on a biologic" answer has no supporting evidence and the interview clearly cut off before biologics came up, the status is set to `unknown` / `truncated` instead. To avoid calling every trailing "..." a churn, the rule requires two independent truncation signals to agree, the model's churn flag and the transcript ending mid-thought with "...", plus the missing evidence. It is honest rather than teaching to the test: the rule triggers on exactly one case here (so its generalization is unproven), and it only ever moves an unsupported certainty to an honest "we do not know", never invents an answer. After the fix the biologic status matches the golden labels on all 10 patients, and the not-on-biologic count drops to zero, which also widens the Q1 range from a collapsed 74 percent to 74 to 76 percent.

**Churn is not random.** About 3 of 50 interviews look cut off (the other 47 are complete). I decide this from the language, a sentence trailing off, an ellipsis, a next step left unresolved, confirmed against the transcript literally ending in "...". The important finding is that this is not random. Patients already on a biologic tell long, complete stories, while those not yet on one tell shorter stories and are the ones that stop early. Pulling one more fact, time since diagnosis, shows why: patients diagnosed over a year ago are all on a biologic, while the newly diagnosed are mostly not. So the incompleteness is largely a timing effect, and it falls on exactly PharmaCorp's target group, the patients not yet on a biologic. The numbers about that group therefore carry the widest error bars.

**Other limits.** The barrier categories overlap (a patient can cite both cost and insurance), the dataset is only 50 synthetic transcripts so subgroup breakdowns are directional, and the target segment analysis rests on 13 patients. On the schema, `age` and `occupation` were extracted but ended up unused in the final analysis, so I would drop them; the evidence fields see little direct use in the charts but earn their place on auditability.

## Where I used AI, and where I did not

I used an AI coding assistant throughout for the pipeline code, the charts, and drafting text. The judgment calls were mine: the schema design, splitting "missing" into three states, choosing to make drug classification deterministic rather than trusting the model, the evaluation setup, and the decision to report answers with confidence levels rather than as flat numbers. I also verified the model's output against my own hand labels rather than taking it on trust, which is how the "unknown collapses to not on a biologic" error was found. The drug dictionary draft came from AI but I curated it to the IBD treatment set. Two enrichment facts used only for the insight sections, time since diagnosis and comorbidities, are pulled by small separate scripts (`src/extract_diagnosis_timing.py`, `src/extract_comorbidities.py`).

## Repository layout

```
data/interviews.json        input transcripts (not included)
data/drug_dict.json         drug name to type mapping
data/golden.json            10 hand labeled records for evaluation
src/pipeline.py             the extraction pipeline (the only required LLM step)
src/schema.py               the Pydantic schema
src/drug_dictionary.py      deterministic drug normalization
src/eval.py                 scoring against the golden set
src/compare_models.py       four model comparison
src/ablate_dictionary.py    dictionary ablation
src/extract_*.py            enrichment passes for the insight sections
tests/                      unit tests (drug normalizer, schema validation, churn consistency rule)
output/records.json         the structured output the notebook reads
analysis.ipynb / analysis.pdf   the analysis
```

## Tests

```bash
python -m pytest tests/ -v
```

Eleven tests covering the drug normalizer, schema validation against a sample model response (a bad enum value and a missing evidence quote are both rejected), the deterministic consistency rule in `normalize_record` (it corrects an unsupported "not on a biologic" only when the interview is both flagged as churned and visibly truncated, and leaves a supported answer untouched), and the pipeline error handling (a failing LLM call is retried, then recorded in `failures.json` rather than crashing the run).

## More case studies

Each of these also passed the case study round of the interview process it was written for.

- [Ride hailing demand prediction](https://github.com/berkekavak/RideHailingPrediction) (Bolt): spatial clustering, demand forecasting and a driver recommendation
- [US Census income prediction](https://github.com/berkekavak/CensusIncomePrediction) (Dataiku): imbalanced classification with a stakeholder presentation
- [Mobile game analytics](https://github.com/berkekavak/MobileGameAnalytics) (Dream Games): KPIs in SQL, an A/B test and purchase prediction
- [Sales probability of a loan request](https://github.com/berkekavak/LoanSalesProbability) (CHECK24): interpretable vs. black box classification
- [Entity name resolution](https://github.com/berkekavak/EntityNameResolution) (Alpas): fuzzy matching of company names

---

*Independent personal work, published as a portfolio piece. Not affiliated with or endorsed by mama health. The company's assignment document and raw interview transcripts are not included in this repository.*
