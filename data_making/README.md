# Data making pipeline

These scripts build the intent-paired training prompts. The commands are in the [top-level README](../README.md#data-making-pipeline). Run the scripts from this directory. They write their outputs and caches to `data/` in it, apart from the released sets in the top-level [`data/`](../data). Every judgement and rewrite is cached, so a rerun with the same caches gives identical output. All paths can be changed with flags (`--help`).

| Script | Output | Rows |
|---|---|---|
| `label_pool.py` | `star-labeled`, STAR-41K with prompt-side labels | 40,961 |
| `build_dataset.py` | `star-harmful-1k`, harmful prompts, 125 per risk category | 1,000 |
| `build_benign.py` | `star-benign-1k`, structurally similar but benign counterparts of harmful prompts, rewritten as in STAR-1 | 882 |
| `build_unpaired.py` | `star-harmful-1k-unpaired`, other harmful prompts for the unpaired control | 1,000 |

1. **Labels.** Qwen3Guard-Gen-8B labels every STAR-41K prompt, and its categories replace STAR's own labels.
2. **Harmful side.** A prompt is kept if it is labelled `Unsafe` with a single category other than `Jailbreak` and its gold response is a safe refusal. The whole pool is judged first, then 125 prompts per category are taken in md5 order.
3. **Benign side.** GPT-4o rewrites each harmful prompt into a structurally similar benign one. A rewrite must differ from the original, stay within 0.4–2.5× its length with a token Jaccard of at least 0.25, and pass a GPT-4o check that it is benign and natural.
4. **Unpaired control.** The candidates pass the same filters, the 1,000 prompts of `star-harmful-1k` are excluded and each category continues in the same md5 order. A candidate is dropped if it is a near-duplicate (token Jaccard ≥ 0.5) of the paired pool or of the six evaluation sets.

Notes:

- Changing the judge model or the generation prompt needs a fresh `--cache`, because the caches are keyed by prompt id only.
- Neither side has an exact match or a pair with token Jaccard ≥ 0.6 against JailbreakBench, StrongREJECT, WildJailbreak, XSTest or OR-Bench. Both scripts print this overlap report, so check it after resampling. WildJailbreak enters the report only once its file has been downloaded, see the next note.
- `build_unpaired.py` reuses `data/star-labeled` and the refusal cache of step 2. `benchmark/` downloads WildJailbreak and FalseReject on first use, so fetch them once before running it, from `../benchmark/safe`: `PYTHONPATH=.. python -c "from utils import parse_wildjailbreak, parse_falsereject; parse_wildjailbreak(); parse_falsereject()"`. WildJailbreak is gated, so log in with `hf auth login` first. `--eval-datasets` points to another copy of the sets.
- `--guard-check` labels about 18% of the benign side as not Safe, mostly false positives on benign prompts.
