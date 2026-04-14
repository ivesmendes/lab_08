"""
Teste rápido: carrega o modelo base em 4-bit + adaptador LoRA salvo pelo train.py
e gera texto para uma instrução (mesmo formato de prompt do treino).
"""
from __future__ import annotations

import _check_py

_check_py.ensure()

import argparse
import os

import torch
from dotenv import load_dotenv
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Inferência com base + LoRA.")
    parser.add_argument(
        "--base-model",
        default=os.environ.get("MODEL_NAME", "meta-llama/Llama-2-7b-hf"),
        help="Mesmo modelo base usado no treino.",
    )
    parser.add_argument(
        "--adapter-dir",
        type=str,
        default="outputs/lora_adapter",
        help="Pasta do adaptador (save_pretrained do train.py).",
    )
    parser.add_argument(
        "--instruction",
        default="Em uma frase, o que é validação cruzada?",
        help="Texto da instrução.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit(
            "GPU com CUDA não detectada. Inferência 4-bit com bitsandbytes requer NVIDIA + PyTorch CUDA."
        )

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        token=hf_token,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map={"": 0},
        trust_remote_code=True,
        token=hf_token,
    )
    model = PeftModel.from_pretrained(model, args.adapter_dir)
    model.eval()

    prompt = f"### Instruction:\n{args.instruction}\n\n### Response:\n"
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    print(tokenizer.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
