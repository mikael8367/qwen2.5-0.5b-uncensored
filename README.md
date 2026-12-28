# Qwen 2.5 0.5B Uncensored — GGUF e fine-tuning LoRA

Este repositório mantém partes do código da arquitetura Transformers e o fluxo de conversão do **checkpoint original**. Também oferece fine-tuning SFT LoRA. LoRA cria um adapter treinado separado; não altera automaticamente a arquitetura nem substitui os pesos originais.

## Treinar um adapter

### Pelo GitHub Actions (teste curto)
1. Abra [Actions](../../actions/workflows/train-lora.yml) e escolha **Train Qwen LoRA example**.
2. Clique **Run workflow** na branch `main`. Para o primeiro teste, mantenha 3 passos e 3 exemplos.
3. Quando terminar, baixe `qwen-lora-adapter-...` na seção Artifacts da execução. O artifact expira em 7 dias.

Este é um teste pequeno com CPU gratuita do GitHub; pode levar alguns minutos ou falhar por limites de memória/tempo. Não é indicado para conjuntos grandes.

### Localmente ou no Colab
Use Python 3.11 (GPU CUDA recomendada; CPU é mais lenta). No terminal, na pasta do repositório:
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-lora.txt
python train_lora.py/train_lora.py --data data/exemplo.jsonl --output-dir outputs/meu-adapter --max-steps 30
```
Edite seu conjunto JSONL; ajuste `--max-steps`, `--max-length` (padrão 256), `--batch-size` e `--learning-rate`. Use `--gradient-checkpointing` para economizar memória. A saída é só o adapter PEFT e tokenizer, não o checkpoint inteiro.

Cada linha JSONL tem `instruction` e `response` como textos não vazios. O dataset `data/exemplo.jsonl` é sintético e editável.

## Privacidade
Este repositório é **público**. Não coloque nomes, conversas privadas, credenciais, dados pessoais/de terceiros ou conteúdo confidencial nos dados de treino. Tudo que for enviado ao runner será processado pela infraestrutura do GitHub. Use dados que você tem direito de usar e faça uma cópia privada antes de editar/publicar seus exemplos.

## Fundir adapter e converter para GGUF
Depois de baixar o artifact do treino, descompacte-o e funda o adapter à mesma versão da base:
```bash
python merge_lora.py --adapter outputs/meu-adapter --output outputs/merged
```
Isso grava um novo checkpoint Transformers em `outputs/merged`; não sobrescreve a base original. Para obter GGUF, rode o conversor llama.cpp usando `outputs/merged` como entrada. O workflow de conversão existente, por padrão, sempre baixa e converte o checkpoint original — ele **não** usa automaticamente o adapter ou o modelo fundido. Conversão e merge exigem espaço/memória extras; se o runner não suportar, faça em uma máquina/Colab com recursos adequados.

## Importante
O treino usa `Mikael6767/Qwen2.5-0.5B-Instruct-uncensored` fixado na revisão `67838374555da944ddbf5501703843685ac040cc`, por Transformers. Não é possível treinar diretamente o GGUF. Editar `configuration_qwen2.py` ou `modeling_qwen2.py` não treina o modelo nem muda seus pesos. Confira licença e permissões antes de redistribuir adapter, checkpoint fundido ou GGUF.
