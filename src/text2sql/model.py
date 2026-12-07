"""Loading a causal language model and generating replies in batches."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

QUANTIZE = ("none", "8bit", "4bit")


def quantization_config(kind: str):
    if kind not in QUANTIZE:
        raise ValueError(f"quantize must be one of {QUANTIZE}, not {kind!r}")
    if kind == "none":
        return None
    from transformers import BitsAndBytesConfig

    if kind == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)


def load(name: str, adapter: str | None = None, quantize: str = "none"):
    if quantize != "none" and adapter:
        raise ValueError("quantize a merged model: python -m text2sql.merge, then pass it as --model")
    tokenizer = AutoTokenizer.from_pretrained(name)
    # decoder-only models continue from the right edge, so batches are padded on the left
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    config = quantization_config(quantize)
    if config is not None:
        model = AutoModelForCausalLM.from_pretrained(name, quantization_config=config, device_map="cuda")
        return model.eval(), tokenizer
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    return model.eval(), tokenizer


def make_generate(model, tokenizer, max_new_tokens: int = 256):
    @torch.inference_mode()
    def generate(batch: list[list[dict]]) -> list[str]:
        prompts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id
        )
        new_tokens = output[:, inputs["input_ids"].shape[1] :]
        return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

    return generate
