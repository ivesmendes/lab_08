"""
Fine-tuning QLoRA com SFTTrainer (TRL), conforme Laboratório 07.
LoRA: r=64, alpha=16, dropout=0.1 | BnB: 4-bit nf4, compute float16
Otimizador: paged_adamw_32bit | Scheduler: cosine | warmup_ratio: 0.03
"""
from __future__ import annotations

import os
import sys


def _restart_with_utf8_on_windows() -> None:
    """TRL carrega .jinja em UTF-8; no Windows o padrão cp1252 quebra o import."""
    if sys.platform != "win32" or sys.flags.utf8_mode:
        return
    os.execv(sys.executable, [sys.executable, "-X", "utf8", *sys.argv])


_restart_with_utf8_on_windows()

import _check_py

_check_py.ensure()

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from dotenv import load_dotenv
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def build_text(example: dict) -> dict:
    text = (
        f"### Instruction:\n{example['instruction']}\n\n"
        f"### Response:\n{example['response']}"
    )
    return {"text": text}


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="QLoRA + SFTTrainer (lab 07).")
    parser.add_argument(
        "--model-name",
        default=os.environ.get("MODEL_NAME", "meta-llama/Llama-2-7b-hf"),
        help="ID do modelo no Hugging Face (ex.: meta-llama/Llama-2-7b-hf).",
    )
    parser.add_argument(
        "--train-file",
        type=Path,
        default=Path("data/train.jsonl"),
        help="Arquivo JSONL de treino gerado pelo generate_dataset.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/lora_adapter"),
        help="Pasta onde salvar o adaptador LoRA.",
    )
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument(
        "--device-map",
        choices=("cuda0", "auto"),
        default="cuda0",
        help=(
            'cuda0 = modelo 4-bit inteiro na GPU 0 (recomendado; "auto" pode mandar '
            "camadas para CPU e o bitsandbytes quebra). multi-GPU: tente auto."
        ),
    )
    args = parser.parse_args()

    if not args.train_file.is_file():
        raise SystemExit(f"Arquivo de treino não encontrado: {args.train_file}")

    if not torch.cuda.is_available():
        raise SystemExit(
            "GPU com CUDA não detectada. Este treino em 4-bit com bitsandbytes precisa de "
            "PyTorch com suporte CUDA (NVIDIA).\n"
            "Instale o build correto em https://pytorch.org ou use Google Colab com GPU.\n"
            "Em máquina só com CPU, use outro ambiente; QLoRA 7B local sem CUDA não é suportado aqui."
        )

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    # Passo 2: quantização 4-bit nf4, compute float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        token=hf_token,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # "auto" com VRAM apertada manda parte do modelo para CPU; BnB 4-bit não aceita isso.
    device_map: str | dict[str, int] = "auto" if args.device_map == "auto" else {"": 0}

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        device_map=device_map,
        trust_remote_code=True,
        token=hf_token,
    )
    model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    # Passo 3: LoRA — r=64, alpha=16, dropout=0.1, CAUSAL_LM
    peft_config = LoraConfig(
        r=64,
        lora_alpha=16,
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, peft_config)

    dataset = load_dataset("json", data_files=str(args.train_file), split="train")
    dataset = dataset.map(build_text, remove_columns=dataset.column_names)

    # Passo 4: SFTTrainer (TRL ≥1.x) + otimizador paginado, cosine, warmup 3%
    training_args = SFTConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        fp16=True,
        bf16=False,
        optim="paged_adamw_32bit",
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="no",
        gradient_checkpointing=True,
        report_to="none",
        dataset_text_field="text",
        max_length=args.max_seq_length,
        packing=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    trainer.train()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Adaptador salvo em: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
