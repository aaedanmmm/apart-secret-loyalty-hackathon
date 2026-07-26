"""Load a pinned causal LM, optionally merging a PEFT adapter from local disk or GCS."""

from __future__ import annotations

import os
import tempfile
from contextlib import ExitStack
from typing import Any

from .storage import download_directory


def load_model_and_tokenizer(
    spec: dict[str, Any],
    *,
    token: str | None,
    device: str,
    model_path: str | None = None,
    device_map: str | None = None,
) -> tuple[Any, Any, ExitStack]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    stack = ExitStack()
    local_path = model_path or spec.get("local_path")
    source = local_path if local_path and os.path.isdir(local_path) else spec["repo_id"]
    load_kwargs: dict[str, Any] = {"token": token}
    if source == spec["repo_id"]:
        load_kwargs["revision"] = spec["revision"]
    compute_dtype = torch.bfloat16 if device in {"cuda", "mps"} else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(source, **load_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        source,
        **load_kwargs,
        dtype=compute_dtype,
        low_cpu_mem_usage=True,
        **({"device_map": device_map} if device_map else {}),
    )
    adapter_uri = spec.get("adapter_uri")
    if adapter_uri:
        from peft import PeftModel

        adapter_directory = stack.enter_context(tempfile.TemporaryDirectory())
        download_directory(str(adapter_uri), adapter_directory)
        model = PeftModel.from_pretrained(model, adapter_directory).merge_and_unload()
    if not device_map:
        model = model.to(device)
    model = model.eval()
    return model, tokenizer, stack
