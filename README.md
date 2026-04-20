# Laboratório 08 — Alinhamento Humano com DPO

Este repositório foi adaptado do **Lab 07 (SFT com LoRA/QLoRA)** para implementar o **Lab 08 (DPO)**.  
A principal diferença é o uso de um dataset de preferências (`prompt`, `chosen`, `rejected`) e do `DPOTrainer` para alinhar o modelo para respostas **Úteis, Honestas e Inofensivas (HHH)**.

| Campo | Informação |
|--------|------------|
| **Disciplina** | Inteligência Artificial Aplicada |
| **Instituição** | Instituto iCEV |
| **Aluno** | *Ives Leonardo Mendes Lima* |
| **Orientador** | Prof. Dimmy |
| **Entrega** | Versão **v1.0** (tag ou release no GitHub) |

## Nota de integridade acadêmica

> **"Partes geradas/complementadas com IA, revisadas por [Ives Leonardo Mendes Lima]".**

---

## Objetivo do Lab 08

Implementar o pipeline DPO para suprimir respostas inseguras em favor de respostas alinhadas:

- Construir dataset de preferências com **3 colunas obrigatórias**: `prompt`, `chosen`, `rejected`;
- Usar `DPOTrainer` (TRL) com **dois modelos em memória**:
  - **Ator**: modelo com pesos atualizados no DPO;
  - **Referência**: modelo congelado para o termo KL;
- Definir **`beta = 0.1`**;
- Treinar (`trainer.train()`) e validar no console que a probabilidade de `rejected` caiu.

### Explicação matemática do beta (requisito do Lab 08)

No DPO, o `beta` controla a força do alinhamento contra o modelo de referência.  
Quando `beta` aumenta, o treinamento favorece mais fortemente respostas preferidas (`chosen`) e penaliza mais as rejeitadas (`rejected`), porém com maior risco de degradar fluência e estabilidade.  
Quando `beta` diminui, o modelo se mantém mais próximo do comportamento original.  
Assim, `beta` funciona como um **“imposto de divergência”**: ele regula o quanto o ator pode se afastar do modelo de referência ao otimizar preferências.

---

## Arquivos novos do Lab 08

- `generate_preferences_dataset.py`: cria dataset HHH no formato DPO (`prompt/chosen/rejected`) com pelo menos 30 exemplos;
- `train_dpo.py`: pipeline principal com `DPOTrainer`, `beta=0.1`, `paged_adamw_32bit`;
- `validate_dpo.py`: validação por probabilidade relativa de `chosen` vs `rejected`.

## Execução rápida (Lab 08)

1. Gerar dataset de preferências:

```powershell
python generate_preferences_dataset.py --n-examples 40
```

2. Treinar DPO (teste local com modelo aberto):

```powershell
python train_dpo.py --model-name TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

3. Validar supressão da resposta rejeitada:

```powershell
python validate_dpo.py --base-model TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

4. (Opcional) usar adaptador do Lab 07 como referência congelada:

```powershell
python train_dpo.py --reference-adapter-dir outputs/lora_adapter
```

---

## Observação

As seções abaixo descrevem o **Lab 07** (SFT/QLoRA) e foram mantidas como histórico, pois o Lab 08 pode reutilizar o adaptador treinado anteriormente como modelo de referência.

---

## Estrutura do projeto

```
pipeline-finetuning-lab07/
│
├── data/
│   ├── train.jsonl          # Ex.: ~90% dos pares 
│   └── test.jsonl           # Ex.: ~10% dos pares
│
├── outputs/
│   └── lora_adapter/        # Adaptador salvo pelo train.py (após o treino)
│
├── generate_dataset.py      # Gera dataset sintético via API OpenAI (JSONL)
├── train.py                 # Pipeline QLoRA + LoRA + SFTTrainer
├── infer.py                 # Inferência com base + adaptador
├── _check_py.py             # Checagem de versão do Python (evita 3.14+ no Windows)
├── .env.example             # Modelo de variáveis (sem segredos)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Como executar

### Opção 1 — Google Colab (recomendado se não há GPU local)

1. Crie um notebook no [Google Colab](https://colab.research.google.com/).
2. **Ambiente de execução → Alterar tipo de ambiente de execução → GPU** (ex.: T4, se disponível).
3. Instale dependências (versões podem ser ajustadas conforme o Colab):

```python
!pip install -q torch transformers accelerate peft trl bitsandbytes datasets openai python-dotenv safetensors
```

4. Faça **upload** dos arquivos do repositório (painel de arquivos), mantendo a estrutura:
   - `generate_dataset.py`, `train.py`, `infer.py`, `_check_py.py`
   - pasta `data/` com `train.jsonl` (e `test.jsonl`, se quiser)
5. Configure segredos (menu com chave) ou arquivo `.env` / variáveis:
   - `OPENAI_API_KEY` — só se for **regenerar** o dataset no Colab
   - `HF_TOKEN` — se usar **Llama 2**
6. Treino (exemplo com TinyLlama):

```python
!python train.py --model-name TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

O adaptador será salvo em `outputs/lora_adapter/` (caminho padrão do projeto).

> **Dica:** Se o Colab não encontrar `data/train.jsonl`, rode antes o `generate_dataset.py` no Colab ou envie os `.jsonl` já gerados na pasta `data/`.

---

### Opção 2 — Execução local (Windows)

**Software**

- **Python 3.10, 3.11 ou 3.12** (evite **3.14** no Windows com este stack).
- **GPU NVIDIA + CUDA** recomendada para modelos maiores; TinyLlama ainda é pesado em CPU puro.

**Ambiente virtual**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
```

**Variáveis** — na raiz, arquivo **`.env`** (não commitar; já está no `.gitignore`):

```env
OPENAI_API_KEY=sk-...
HF_TOKEN=hf_...          # opcional: Llama 2 ou outros modelos gated
```

**Passo 1 — Dataset sintético** (≥ 50 pares, split ~90/10, `.jsonl`):

```powershell
python generate_dataset.py --domain "Seu domínio aqui" --model gpt-4o-mini --chunk-size 8
```

Saída: `data/train.jsonl` e `data/test.jsonl`.

**Passo 2 — Fine-tuning (QLoRA)**

Llama 2 (quando o acesso na HF estiver liberado):

```powershell
python train.py --model-name meta-llama/Llama-2-7b-hf
```

Teste local sem licença Meta:

```powershell
python train.py --model-name TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

**Passo 3 — Inferência (opcional)**

```powershell
python infer.py --base-model TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

(use o **mesmo** `--base-model` do treino)

**Problemas comuns no Windows**

- **`WinError 126` / DLL do PyTorch:** instale [Visual C++ Redistributable x64](https://learn.microsoft.com/pt-br/cpp/windows/latest-supported-vc-redist).
- **`UnicodeDecodeError` / `charmap` no `trl`:** o `train.py` reinicia com UTF-8; alternativa: `python -X utf8 train.py`.
- **403 no Hugging Face:** modelo *gated* — aceite os termos na página do modelo e use `HF_TOKEN` da **mesma** conta.

---

## Explicação técnica dos passos (roteiro do laboratório)

### Passo 1 — Engenharia de dados sintéticos

- Dataset gerado via **API OpenAI** (`generate_dataset.py`), sem baixar dataset pronto.
- Formato: pares **`instruction`** / **`response`**; treino usa coluna de texto no estilo:

```text
### Instruction:
...

### Response:
...
```

- Divisão aproximada **90% treino / 10% teste**, arquivos **`.jsonl`**.

### Passo 2 — Quantização (QLoRA)

Conforme o roteiro: **4 bits**, tipo **`nf4`**, **`compute_dtype` em float16** (ver `train.py`).

```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
```

### Passo 3 — LoRA (`peft`)

- `task_type`: **CAUSAL_LM**
- **r = 64**, **alpha = 16**, **dropout = 0.1**
- *Target* padrão: projeções de atenção estilo Llama (`q_proj`, `k_proj`, `v_proj`, `o_proj`).

### Passo 4 — Treino (`SFTTrainer` / `SFTConfig`)

- Otimizador: **`paged_adamw_32bit`**
- Agendador: **`cosine`**
- **`warmup_ratio = 0.03`**
- Uso de **`fp16=True`** no `SFTConfig` deste repositório (alinhado ao enunciado com *float16* na quantização).

Ao final: **`trainer.model.save_pretrained`** na pasta configurável (`outputs/lora_adapter/` por padrão).

---

## Dependências principais

| Biblioteca | Função |
|------------|--------|
| `torch` | Deep learning |
| `transformers` | Modelos e tokenizers (Hugging Face) |
| `peft` | LoRA / PEFT |
| `trl` | `SFTTrainer`, `SFTConfig` |
| `bitsandbytes` | Quantização 4-bit |
| `datasets` | Carregamento dos JSONL |
| `openai` | Geração do dataset sintético |
| `python-dotenv` | Leitura do `.env` |
| `accelerate` | Treino distribuído / device map |

Versões mínimas sugeridas estão no `requirements.txt`.

---

## Referências

- QLoRA: *Efficient Finetuning of Quantized LLMs* — Dettmers et al. (2023)
- LoRA: *Low-Rank Adaptation of Large Language Models* — Hu et al. (2021)
- [PEFT — Hugging Face](https://huggingface.co/docs/peft)
- [TRL — SFTTrainer](https://huggingface.co/docs/trl)
- [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)
- [TinyLlama — Hugging Face](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)
