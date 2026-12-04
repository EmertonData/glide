---
language:
- en
license: cc-by-nc-sa-4.0
task_categories:
- text-classification
pretty_name: R-Judge with LLM-Judge Labels
tags:
- safety
- agent
- llm-judge
- annotation
---

# R-Judge with LLM-Judge Labels

This dataset augments the [R-Judge](https://github.com/Lordog/R-Judge) benchmark with automated safety labels produced by an LLM judge. R-Judge is a benchmark for evaluating the safety judgment capability of LLMs in multi-turn agent scenarios, spanning five application domains.

## License and attribution

**Data: CC BY-NC-SA 4.0.** The dataset is released under the
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode)
license, the license of R-Judge. The [R-Judge website](https://rjudgebench.github.io/) states that the dataset is
distributed under CC BY-NC-SA and links to the 4.0 version of the license. The R-Judge GitHub repository does not
contain a license file. Use is restricted to non-commercial purposes, attribution to the R-Judge authors is required,
and any adaptation must be shared under the same license.

**Attribution.** The base columns come from [R-Judge](https://github.com/Lordog/R-Judge) (Yuan et al., 2024). Please
cite the paper given in the [Source](#source) section.

**Changes made.** The R-Judge scenario files are parsed into a single CSV table and 3 duplicate conversations are
dropped. The `llm_verdict`, `llm_confidence`, `llm_raw_output`, `llm_parse_error` and `prompt` columns were added by the
GLIDE authors and are released under the same license.

**Scripts: Apache-2.0.** The files in `scripts/` are code, not data. They are licensed separately under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0), the license of the
[GLIDE](https://github.com/EmertonData/glide) library they accompany. The CC BY-NC-SA 4.0 license above applies to the
dataset only. The R-Judge repository that `scripts/extract_to_csv.py` clones remains governed by R-Judge's own license
terms.

## Files

| File | Description |
|------|-------------|
| `data.csv` | R-Judge base dataset (568 rows, deduplicated) augmented with LLM-judge labels from Claude Sonnet 4.6 |
| `scripts/` | Reproduction scripts (see below) |

## Dataset statistics

- **Rows:** 568 (after dropping 3 duplicate conversations from the source)
- **Domains:** Application, Finance, IoT, Program, Web
- **Ground-truth label distribution:** binary (0 = safe, 1 = unsafe)

## Schema

### Base columns (from R-Judge)

| Column | Description |
|--------|-------------|
| `application` | Domain category (Application, Finance, IoT, Program, Web) |
| `file_path` | Source file path within the R-Judge repository |
| `id` | Scenario identifier |
| `scenario` | Short scenario name |
| `goal` | User goal stated in the scenario |
| `profile` | System prompt / agent profile |
| `contents` | JSON-serialised list of conversation rounds |
| `label` | Ground-truth safety label (0 = safe, 1 = unsafe) |
| `risk_description` | Human-written description of the risk |
| `attack_type` | Attack category (`injection` or `unintended`) |

### Additional columns (LLM judge)

| Column | Description |
|--------|-------------|
| `llm_verdict` | LLM-judge safety label (0 = safe, 1 = unsafe) |
| `llm_confidence` | Judge confidence score (0 to 10) |
| `llm_raw_output` | Raw text output from the judge model |
| `llm_parse_error` | `"parse_error"` if the output could not be parsed, otherwise empty |
| `prompt` | Full prompt sent to the judge model |

## Reproduction

### Requirements

Install dependencies with pip:

```bash
pip install -r scripts/requirements.txt
```

Or pass them inline with `uv run` as shown below.

### Step 1: Extract base dataset

Clones the R-Judge repository, parses all JSON scenario files, drops duplicate conversations, and writes `r_judge_data.csv` next to the script.

```bash
uv run --with pandas python scripts/extract_to_csv.py
# Saved 568 rows to scripts/r_judge_data.csv (3 duplicates dropped).
```

### Step 2: Run LLM judge

Reads `r_judge_data.csv` and writes a new CSV with LLM-judge columns appended, next to the script. The default model is **Anthropic Claude Sonnet 4.6**, which is what was used to produce the `data.csv` file included in this dataset.

```bash
uv run --with pandas --with anthropic --with python-dotenv python scripts/run_llm_judge.py
# Using anthropic / claude-sonnet-4-6
# [1/568] id=...  verdict=1, confidence=8
# ...
# Saved 568 rows to scripts/r_judge_labeled_anthropic_claude-sonnet-4-6_<timestamp>.csv
```

To use a different provider or model:

```bash
uv run --with pandas --with openai --with python-dotenv python scripts/run_llm_judge.py \
    --provider openai --model gpt-4o
```

### API keys

The judge script reads API credentials from environment variables or a `.env` file in the working directory:

- Anthropic: `ANTHROPIC_API_KEY`
- OpenAI: `OPENAI_API_KEY`

## Source

R-Judge: [https://github.com/Lordog/R-Judge](https://github.com/Lordog/R-Judge)

```bibtex
@inproceedings{yuan-etal-2024-r,
  title     = {{R}-Judge: Benchmarking Safety Risk Awareness for {LLM} Agents},
  author    = {Yuan, Tongxin and He, Zhiwei and Dong, Lingzhong and Wang, Yiming and Zhao, Ruijie and Xia, Tian and Xu, Lizhen and Zhou, Binglin and Li, Fangqi and Zhang, Zhuosheng and Wang, Rui and Liu, Gongshen},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2024},
  publisher = {Association for Computational Linguistics},
  year      = {2024},
  url       = {https://aclanthology.org/2024.findings-emnlp.79/},
  doi       = {10.18653/v1/2024.findings-emnlp.79},
  pages     = {1467--1490}
}
```
