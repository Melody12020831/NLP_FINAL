from __future__ import annotations

from dataclasses import dataclass


@dataclass
class QwenGenerator:
    model_name_or_path: str = "Qwen/Qwen2.5-1.5B-Instruct"
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.95

    def __post_init__(self) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install transformers and torch before Qwen inference.") from exc

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path, trust_remote_code=True)

        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        elif torch.cuda.is_available():
            # V100 etc: float16 may cause NaN; use float32, still fits in 32GB for 1.5B model
            dtype = torch.float32
        else:
            dtype = torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )

    def generate(self, messages: list[dict[str, str]], n: int = 1) -> list[str]:
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=self.temperature > 0,
            temperature=self.temperature,
            top_p=self.top_p,
            num_return_sequences=n,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        prompt_len = inputs["input_ids"].shape[-1]
        return [
            self.tokenizer.decode(output[prompt_len:], skip_special_tokens=True)
            for output in outputs
        ]
