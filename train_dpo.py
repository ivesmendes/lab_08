from __future__ import annotations

import os
import sys


def _restart_with_utf8_on_windows() -> None:
    if sys.platform != "win32" or sys.flags.utf8_mode:
        return
    os.execv(sys.executable, [sys.executable, "-X", "utf8", *sys.argv])


_restart_with_utf8_on_windows()

import _check_py

_check_py.ensure()

import argparse
import math
from pathlib import Path

import torch
from datasets import load_dataset
from dotenv import load_dotenv
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer


def validate_dataset_columns(dataset) -> None:
    required = {"prompt", "chosen", "rejected"}
    got = set(dataset.column_names)
    missing = required - got
    if missing:
        raise SystemExit(
            f"Dataset inválido para DPO. Faltam colunas: {sorted(missing)}. "
            f"Encontrado: {sorted(got)}"
        )


def load_quantized_model(model_name: str, hf_token: str | None):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map={"": 0},
        trust_remote_code=True,
        token=hf_token,
    )
    return model


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="DPOTrainer para o Lab 08 (HHH).")
    parser.add_argument(
        "--model-name",
        default=os.environ.get("MODEL_NAME", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
        help="Modelo base (ex.: TinyLlama/... ou meta-llama/Llama-2-7b-hf).",
    )
    parser.add_argument(
        "--train-file",
        type=Path,
        default=Path("data/dpo_train.jsonl"),
        help="JSONL de treino com prompt/chosen/rejected.",
    )
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=Path("data/dpo_test.jsonl"),
        help="JSONL de validação com prompt/chosen/rejected.",
    )
    parser.add_argument(
        "--reference-adapter-dir",
        type=Path,
        default=Path("outputs/lora_adapter"),
        help=(
            "Adaptador do Lab 07 para o modelo de referência (congelado). "
            "Use --no-reference-adapter para ignorar."
        ),
    )
    parser.add_argument(
        "--no-reference-adapter",
        action="store_true",
        help="Não carregar adaptador no modelo de referência.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/dpo_adapter"),
        help="Pasta para salvar adaptador alinhado por DPO.",
    )
    parser.add_argument("--beta", type=float, default=0.1, help="Hiperparâmetro beta do DPO (Lab: 0.1).")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit(
            "GPU com CUDA não detectada. DPO em 4-bit com bitsandbytes requer NVIDIA + PyTorch CUDA."
        )
    if not args.train_file.is_file():
        raise SystemExit(f"Arquivo de treino não encontrado: {args.train_file}")
    if args.eval_file and not args.eval_file.is_file():
        raise SystemExit(f"Arquivo de validação não encontrado: {args.eval_file}")

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        token=hf_token,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    actor_model = load_quantized_model(args.model_name, hf_token)
    actor_model = prepare_model_for_kbit_training(actor_model)
    actor_model.config.use_cache = False
    if hasattr(actor_model, "enable_input_require_grads"):
        actor_model.enable_input_require_grads()

    actor_lora = LoraConfig(
        r=64,
        lora_alpha=16,
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    actor_model = get_peft_model(actor_model, actor_lora)

    ref_model = load_quantized_model(args.model_name, hf_token)
    if (not args.no_reference_adapter) and args.reference_adapter_dir.is_dir():
        ref_model = PeftModel.from_pretrained(ref_model, str(args.reference_adapter_dir))
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    train_dataset = load_dataset("json", data_files=str(args.train_file), split="train")
    validate_dataset_columns(train_dataset)
    eval_dataset = None
    if args.eval_file.is_file():
        eval_dataset = load_dataset("json", data_files=str(args.eval_file), split="train")
        validate_dataset_columns(eval_dataset)

    steps_per_epoch = max(
        1,
        math.ceil(len(train_dataset) / max(1, args.batch_size * args.grad_accum)),
    )
    total_steps = max(1, math.ceil(steps_per_epoch * args.epochs))
    warmup_steps = max(1, int(total_steps * 0.03))

    use_bf16 = torch.cuda.is_bf16_supported()

    training_args = DPOConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        beta=args.beta,
        max_length=args.max_length,
        fp16=not use_bf16,
        bf16=use_bf16,
        optim="paged_adamw_32bit",
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        logging_steps=10,
        save_strategy="no",
        gradient_checkpointing=True,
        report_to="none",
    )

    trainer_kwargs = {
        "model": actor_model,
        "ref_model": ref_model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
    }
    if "processing_class" in DPOTrainer.__init__.__code__.co_varnames:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = DPOTrainer(**trainer_kwargs)
    trainer.train()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Adaptador DPO salvo em: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
