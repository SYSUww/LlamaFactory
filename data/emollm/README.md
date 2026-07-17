# EmoLLM SFT data

`emollm_sft.json` is converted from the multi-turn dataset used by the current
EmoLLM V3 and Llama 3 training configurations:
`/Users/abandon/Desktop/project/EmoLLM/datasets/multi_turn_dataset_2.json`.

- Source project: EmoLLM
- Upstream dataset: CPsyCounD
- Imported subset: general multi-turn psychological counseling dialogue only
- Imported records: 3,134 conversations / 24,443 user-assistant turns
- LlamaFactory dataset name: `emollm_sft`
- Output format: multi-turn ShareGPT-style messages with a separate system prompt

The source contains 3 exactly duplicated conversations and repeated individual
turns. They are preserved so this import remains a faithful format conversion.
Build a separately deduplicated, leakage-free holdout set before comparing models.

The EmoLLM repository is MIT licensed, while this dataset is attributed to
CPsyCounD by EmoLLM. Confirm the upstream dataset terms before commercial use.
Role-play datasets, the legacy `data.json`, and the local Cantonese data file are
intentionally excluded from this import.

Regenerate the converted file from the sibling EmoLLM checkout with:

```bash
python scripts/import_emollm_data.py
```
