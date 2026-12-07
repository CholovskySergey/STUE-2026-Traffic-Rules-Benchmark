# Sources of the copied prompts

Third-party prompt texts, copied so that each model gets the input format of its own card or repository.

| File | Source | Used by |
|---|---|---|
| `ministral3.txt` | `SYSTEM_PROMPT.txt` of https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512 (checked 2026-10-30; `{today}` fixed to 2026-10-30) | `prompts.py`, format `ministral3` |
| `autodrive_r2_template.txt` | `QUESTION_TEMPLATE` of the AutoDrive-R2 repository (model `GD-ML/AutoDrive-R2-7B`), verbatim | `ego_probe.py` |
| `onevl_impromptu_prompt.txt` | Impromptu test prompt of `infer_onevl.py`, https://github.com/xiaomi-research/onevl (model `xiaomi-research/OneVL_Impromptu`) | `ego_probe.py` |
