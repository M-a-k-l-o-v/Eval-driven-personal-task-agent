# BAYMAX — todo

Status is checked against this repo's own commit history, not against this file or anyone's self-report. Tick an item only once the commits back it up.

- [ ] Download Qwen 2.5 1.5B weights + Ronin's LoRA adapter; `HAVE_MLX=1`, run `pytest.mark.mlx_local`
- [ ] Remaining MLXBackend work — output adapter (translates the model's output into `AgentResponse`)
- [ ] End-to-end eval on the fine-tuned model via MLX
- [ ] Then: blog post → arXiv preprint → HF model card

Ronin (Ahmed) owns data and training: the real training run, model registration in `models/models.json`, `results/v2-qwen-lora-final.json`, and the training/eval sections of the blog post and HF card.
