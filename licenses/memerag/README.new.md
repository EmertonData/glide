---
license: cc-by-nc-4.0
task_categories:
  - text-classification
language:
  - en
  - de
  - es
  - fr
  - hi
tags:
  - rag
  - faithfulness
  - llm-evaluation
  - glide
---

# MEMERAG Faithfulness LLM-Judge Labels

This dataset extends [MEMERAG](https://github.com/amazon-science/MEMERAG) (Cruz Blandón et al., 2025, ACL 2025,
[arXiv:2502.17163](https://arxiv.org/abs/2502.17163)) with LLM-judge faithfulness predictions from `gpt-5.4`, reusing
MEMERAG's own data and judge prompt templates.

## License and attribution

**Data: CC BY-NC 4.0.** The dataset is released under the
[Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/legalcode)
license, the license of MEMERAG, which is stated in the
[`LICENSE` file of the MEMERAG repository](https://github.com/amazon-science/MEMERAG/blob/main/LICENSE). Use is
restricted to non-commercial purposes, and attribution to the MEMERAG authors is required.

**Attribution.** The `query_id`, `language`, `query`, `context`, `sentence_id`, `sentence`, `factuality`,
`fine_grained_factuality` and `relevance` columns come from
[MEMERAG](https://github.com/amazon-science/MEMERAG) (Cruz Blandón et al., 2025, Amazon). Please cite the paper given
in the [Source](#source) section. MEMERAG's queries and passages originate from MIRACL, licensed under Apache-2.0, as
listed in the
[`THIRD-PARTY-LICENSES` file of the MEMERAG repository](https://github.com/amazon-science/MEMERAG/blob/main/THIRD-PARTY-LICENSES).

**Changes made.** Answer sentences whose human label is `"Challenging to determine"` are dropped, and the human
`factuality` verdict is binarized. The `example_id`, `llm_judge_label` and `raw_llm_output` columns were added by the
GLIDE authors and are released under the same license.

**Intended use.** MEMERAG is a meta-evaluation benchmark and its authors state that its data should not be used to
train models. The same applies to this dataset.

**Scripts: Apache-2.0.** The files in `scripts/` are code, not data. They are licensed separately under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0), the license of the
[GLIDE](https://github.com/EmertonData/glide) library they accompany. The CC BY-NC 4.0 license above applies to the
dataset only. The MEMERAG data and prompt templates that `scripts/download_dataset.py` fetches remain governed by
MEMERAG's own license.

## Files

| File | Description |
|------|-------------|
| `memerag_llm_judge_<prompt_variant>_<model>.jsonl` | LLM-judge predictions (produced by `scripts/annotate_memerag.py`) |
| `scripts/` | Reproduction scripts (see below) |

## Dataset statistics

- **Source**: MEMERAG per-sentence human annotations, built on MIRACL
- **Languages**: English, German, Spanish, French, Hindi
- **Total records**: 2,322 answer sentences before dropping ambiguous labels (see below)
- **Labels**: binary (0 = Not Supported, 1 = Supported)

## Schema

| Column | Type | Description |
|--------|------|--------------|
| `example_id` | string | Unique identifier (`<language>_<query_id>_<sentence_id>`) |
| `query_id` | int | MEMERAG/MIRACL query identifier |
| `language` | string | One of `en`, `de`, `es`, `fr`, `hi` |
| `query` | string | The question |
| `context` | list | Retrieved passages, as `{"text": ...}` dicts, as released |
| `sentence_id` | int | Index of the sentence within its answer |
| `sentence` | string | The answer sentence being judged |
| `factuality` | int | Human ground-truth label: `1` for `"Supported"`, `0` for `"Not Supported"` |
| `fine_grained_factuality` | string | Finer-grained human category for the `factuality` verdict (e.g. `"Contradiction"`, `"Direct paraphrase"`) |
| `relevance` | string | How the sentence relates to the question (e.g. `"Directly answers the question"`) |
| `llm_judge_label` | int | Judge's predicted label, encoded the same way as `factuality` |
| `raw_llm_output` | string | Full raw completion returned by the judge model |

Answer sentences whose human label is `"Challenging to determine"` (neither `"Supported"` nor `"Not Supported"`) are
dropped before annotation, since they carry no clean binary ground truth.

## Reproduction

Install dependencies:

```bash
pip install -r scripts/requirements.txt
```

Then, from the repository root, download MEMERAG's per-sentence data and judge prompt templates:

```bash
python scripts/download_dataset.py --output-dir data/MEMERAG
```

Finally, generate the labels:

```bash
export OPENAI_API_KEY=...
python scripts/annotate_memerag.py --prompt-variant ag_cot --model gpt-5.4 \
    --output memerag_llm_judge.jsonl
```

Requires an OpenAI API key set as `OPENAI_API_KEY`. Checkpoints to `--output` and can be safely interrupted and
resumed. Run with `--help` for the full list of options (retries, temperature, output token cap).

`ag_cot` (annotation guidelines + chain-of-thought) is MEMERAG's best-performing prompting strategy and is the
default. All 4 variants are supported via `--prompt-variant` (`zero_shot`, `cot`, `ag`, `ag_cot`). `cot` and `ag_cot`
ask the model to write a free-text `<rationale>` block before its label, so their completions run longer. `zero_shot`
and `ag` only ask for the label.

Pass `--limit N` to annotate only the first N sentences, e.g. as a pilot run to sanity-check the actual completion
length before committing to a full run:

```bash
python scripts/annotate_memerag.py --prompt-variant ag_cot --model gpt-5.4 \
    --limit 20 --output pilot.jsonl
```

Pass `--push-to-hub` to additionally upload the resulting JSONL file and this `README.md` (as the dataset card) to a
Hugging Face dataset repository, named by `--hf-repo-id`, creating it as a public repo if it does not already exist.
Requires a Hugging Face access token with write access, set as `HF_TOKEN` or via a prior `huggingface-cli login`:

```bash
export HF_TOKEN=...
python scripts/annotate_memerag.py --prompt-variant ag_cot --model gpt-5.4 \
    --output memerag_llm_judge.jsonl --push-to-hub
```

## Source

```bibtex
@inproceedings{blandon2025memerag,
  title={Memerag: A multilingual end-to-end meta-evaluation benchmark for retrieval augmented generation},
  author={Bland{\'o}n, Mar{\'\i}a Andrea Cruz and Talur, Jayasimha and Charron, Bruno and Liu, Dong and Mansour, Saab and Federico, Marcello},
  booktitle={Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages={22577--22595},
  year={2025}
}
```
