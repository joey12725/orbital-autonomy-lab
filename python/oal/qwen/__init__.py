"""Language-model policy pipeline: dataset, rendering, LoRA training, evaluation.

Importing this package does not import torch or transformers. Public entry points:

- `oal.qwen.render`: `messages_for`, `response_text`, `parse_action`, `render_record`,
  `numeric_view`, `facts`, `SYSTEM_INSTRUCTION`.
- `oal.qwen.dataset`: `validate_row`, `build`, `write`, `load_split`, `split_of`,
  `statistics`; command line `python -m oal.qwen.dataset`.
- `oal.qwen.config`: `load`, `validate`, `require_valid`, `config_sha256`.
- `oal.qwen.train_lora`: command line `python -m oal.qwen.train_lora`.
- `oal.qwen.evaluate`: `evaluate`; command line `python -m oal.qwen.evaluate`.
- `oal.qwen.dryrun`: the CPU gate, `python -m oal.qwen.dryrun`.
"""
