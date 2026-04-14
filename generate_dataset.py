"""
Gera dataset sintético (instrução + resposta) via API OpenAI.
Requisito do laboratório: ≥50 pares, split ~90/10, saída .jsonl
"""
from __future__ import annotations

import _check_py

_check_py.ensure()

import argparse
import json
import os
import random
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import APIError, OpenAI


def _parse_model_json(content: str) -> list[dict]:
    content = content.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", content)
    if fence:
        content = fence.group(1).strip()
    data = json.loads(content)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("items", "pairs", "data", "examples"):
            arr = data.get(key)
            if isinstance(arr, list):
                return arr
    raise ValueError("JSON da API: esperado lista ou objeto com chave 'items' / 'pairs'.")


def _call_openai_json(
    client: OpenAI,
    model: str,
    system: str,
    user: str,
    *,
    use_json_object: bool,
) -> str:
    base: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.6,
    }
    if use_json_object:
        base["response_format"] = {"type": "json_object"}
    try:
        resp = client.chat.completions.create(**base, max_completion_tokens=8192)
    except TypeError:
        resp = client.chat.completions.create(**base, max_tokens=8192)
    return (resp.choices[0].message.content or "").strip()


def _fetch_chunk(
    client: OpenAI,
    model: str,
    domain: str,
    count: int,
    batch_index: int,
    *,
    use_json_object: bool,
) -> list[dict]:
    system = (
        "Você gera dados de treinamento para fine-tuning. "
        'Responda só com JSON: objeto raiz com chave "items" (array). '
        'Cada elemento: {"instruction": string, "response": string}. '
        "Use aspas duplas e escape \\\" dentro de textos se necessário. "
        "Sem markdown, sem texto fora do JSON. "
        "Mantenha cada resposta objetiva (ideal ≤ 500 caracteres) para JSON válido."
    )
    user = (
        f"Domínio: {domain}.\n"
        f"Lote {batch_index + 1}: exatamente {count} itens em \"items\", "
        "todos distintos dos anteriores, em português."
    )
    last_err: Exception | None = None
    for attempt in range(3):
        raw = _call_openai_json(client, model, system, user, use_json_object=use_json_object)
        try:
            items = _parse_model_json(raw)
        except (json.JSONDecodeError, ValueError) as e:
            last_err = e
            user = (
                f"{user}\n\n(O JSON anterior veio inválido: {e!s}. "
                "Gere de novo JSON bem formado, sem quebras dentro de strings.)"
            )
            continue
        cleaned = []
        for it in items:
            if not isinstance(it, dict):
                continue
            ins = it.get("instruction")
            out = it.get("response")
            if isinstance(ins, str) and isinstance(out, str) and ins.strip() and out.strip():
                cleaned.append({"instruction": ins.strip(), "response": out.strip()})
        if len(cleaned) >= max(1, count // 2):
            return cleaned
        last_err = RuntimeError(f"Poucos pares válidos no lote: {len(cleaned)}")
    raise RuntimeError(f"Falha ao obter lote da API após tentativas: {last_err}") from last_err


def generate_pairs(
    client: OpenAI,
    model: str,
    domain: str,
    min_pairs: int,
    extra: int,
    chunk_size: int,
) -> list[dict]:
    target = min_pairs + extra
    use_json = True
    seen: set[tuple[str, str]] = set()
    all_rows: list[dict] = []
    batch_idx = 0
    stagnant = 0
    while len(all_rows) < target:
        before = len(all_rows)
        need = min(chunk_size, target - len(all_rows) + 2)
        try:
            chunk = _fetch_chunk(
                client, model, domain, need, batch_idx, use_json_object=use_json
            )
        except APIError:
            if use_json:
                use_json = False
                chunk = _fetch_chunk(
                    client, model, domain, need, batch_idx, use_json_object=False
                )
            else:
                raise
        for row in chunk:
            key = (row["instruction"].lower()[:200], row["response"][:200])
            if key in seen:
                continue
            seen.add(key)
            all_rows.append(row)
        batch_idx += 1
        if len(all_rows) == before:
            stagnant += 1
            if stagnant >= 6:
                raise RuntimeError(
                    "A API não trouxe pares novos (só duplicados ou lotes vazios). "
                    "Tente outro --domain, aumente --chunk-size ou use --model gpt-4o-mini."
                )
        else:
            stagnant = 0
        if batch_idx > 40:
            raise RuntimeError("Muitas rodadas sem atingir min_pairs; verifique a API ou o domínio.")
    return all_rows[:target]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Gera dataset sintético via OpenAI.")
    parser.add_argument(
        "--domain",
        default="Conceitos de aprendizado de máquina e boas práticas para iniciantes",
        help="Tema do dataset (instruções/respostas no mesmo domínio).",
    )
    parser.add_argument("--min-pairs", type=int, default=50, help="Mínimo de pares (lab: ≥50).")
    parser.add_argument(
        "--extra",
        type=int,
        default=8,
        help="Pares extras além do mínimo (margem após split / duplicados).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=12,
        help="Pares por chamada à API (lotes menores = JSON mais estável).",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.9,
        help="Fração para treino (lab: ~90%%).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data"),
        help="Pasta de saída para train.jsonl e test.jsonl.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_DATASET_MODEL", "gpt-3.5-turbo"),
        help="Modelo OpenAI (ex.: gpt-3.5-turbo, gpt-4o-mini, gpt-4o).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed para split reprodutível.")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit(
            "Defina OPENAI_API_KEY (variável de ambiente ou arquivo .env). "
            "Veja README.md — não commite a chave."
        )

    client = OpenAI(api_key=api_key)
    pairs = generate_pairs(
        client,
        args.model,
        args.domain,
        args.min_pairs,
        args.extra,
        args.chunk_size,
    )
    random.seed(args.seed)
    random.shuffle(pairs)
    n_train = int(len(pairs) * args.train_ratio)
    train_rows = pairs[:n_train]
    test_rows = pairs[n_train:]

    train_path = args.out_dir / "train.jsonl"
    test_path = args.out_dir / "test.jsonl"
    write_jsonl(train_path, train_rows)
    write_jsonl(test_path, test_rows)

    print(f"Total de pares: {len(pairs)}")
    print(f"Treino: {len(train_rows)} -> {train_path.resolve()}")
    print(f"Teste:  {len(test_rows)} -> {test_path.resolve()}")


if __name__ == "__main__":
    main()
