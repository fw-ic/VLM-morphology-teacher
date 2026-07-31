# =============================================================================
# 
#
# Copyright (c) 2026 Futurewei Technologies, Inc.
#
# All rights reserved.
# Licensed under the MIT License (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#      https://opensource.org/licenses/MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A 
# PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT 
# HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION 
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE 
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
# =============================================================================

"""Minimal Qwen image-text interface for option-scoring inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from PIL import Image


@dataclass(frozen=True)
class QwenInferenceConfig:
    model_id: str = "Qwen/Qwen3.5-9B"
    local_model_dir: str | None = None
    adapter_path: str | None = None
    dtype: str = "bfloat16"
    device_map: str = "auto"
    attn_implementation: str | None = None
    trust_remote_code: bool = True


class QwenOptionScorer:
    """Load Qwen once, then generate evidence or score A/B/C option tokens."""

    def __init__(self, config: QwenInferenceConfig) -> None:
        self.config = config
        self._load()

    @property
    def model_ref(self) -> str:
        if self.config.local_model_dir:
            path = Path(self.config.local_model_dir)
            if not path.exists():
                raise FileNotFoundError(f"Local model directory does not exist: {path}")
            return str(path)
        return self.config.model_id

    def _load(self) -> None:
        import torch

        # Transformers 5 imports FP8 helpers unavailable in older non-FP8 torch builds.
        if not hasattr(torch, "float8_e8m0fnu"):
            torch.float8_e8m0fnu = torch.uint8

        from transformers import AutoModelForImageTextToText, AutoProcessor

        dtype = {
            "auto": "auto",
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[self.config.dtype]
        kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "device_map": self.config.device_map,
            "trust_remote_code": self.config.trust_remote_code,
            "low_cpu_mem_usage": True,
        }
        if self.config.attn_implementation:
            kwargs["attn_implementation"] = self.config.attn_implementation

        self.processor = AutoProcessor.from_pretrained(
            self.model_ref,
            trust_remote_code=self.config.trust_remote_code,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(self.model_ref, **kwargs)
        if self.config.adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(
                self.model,
                self.config.adapter_path,
                is_trainable=False,
            )
        self.model.eval()
        self.torch = torch

    def _inputs(self, image_path: str | Path, prompt: str) -> dict[str, Any]:
        image = Image.open(image_path).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        )
        input_device = self.model.device
        return {
            key: value.to(input_device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }

    def generate_evidence(
        self,
        image_path: str | Path,
        prompt: str,
        *,
        max_new_tokens: int = 192,
    ) -> str:
        inputs = self._inputs(image_path, prompt)
        with self.torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=0.0,
                top_p=1.0,
            )
        generated = output_ids[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(
            generated,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

    def score_options(
        self,
        image_path: str | Path,
        prompt: str,
        option_tokens: Sequence[str],
    ) -> dict[str, Any]:
        if not option_tokens:
            raise ValueError("option_tokens must be non-empty")
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("Qwen processor does not expose a tokenizer")

        token_ids: dict[str, int] = {}
        for option in option_tokens:
            encoded = tokenizer.encode(option, add_special_tokens=False)
            if len(encoded) != 1:
                raise ValueError(f"Option {option!r} is not one tokenizer token: {encoded}")
            token_ids[option] = int(encoded[0])

        inputs = self._inputs(image_path, prompt)
        with self.torch.no_grad():
            logits = self.model(**inputs).logits[0, -1, :]
        ids = self.torch.tensor(
            [token_ids[option] for option in option_tokens],
            dtype=self.torch.long,
            device=logits.device,
        )
        selected_logits = logits.index_select(0, ids)
        logprobs = self.torch.nn.functional.log_softmax(selected_logits.float(), dim=0)
        probs = self.torch.exp(logprobs)
        scores = {
            option: {
                "token_id": token_ids[option],
                "logit": float(selected_logits[index].float().item()),
                "logprob": float(logprobs[index].item()),
                "prob": float(probs[index].item()),
            }
            for index, option in enumerate(option_tokens)
        }
        selected = max(option_tokens, key=lambda option: float(scores[option]["prob"]))
        return {"selected_option": selected, "options": scores}
