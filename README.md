# Qwen 2.5 0.5B Uncensored — GGUF e fine-tuning LoRA

Este repositório mantém os arquivos de arquitetura Transformers e o fluxo de conversão do **checkpoint original**. Agora também oferece SFT LoRA separado; ele não altera nem substitui os arquivos de arquitetura nem os pesos originais.

## Treinar um adapter (iniciantes)

### Opção A — GitHub Actions (exemplo curto)
1. Abra [Actions](../../actions/workflows/train-lora.yml) e selecione **Train Qwen LoRA example**.
2. Clique **Run workflow** na branch `main`. Para primeira execução mantenha 3 passos e 3 exemplos.
3. Quando acabar, abra a execução e baixe o artifact `qwen-lora-adapter-...` na seção Artifacts. Ele expira em 7 dias. Runner CPU gratuito pode levar alguns minutos ou falhar por limite de memória/tempo; não use para conjuntos grandes.

### Opção B — sua máquina ou Colab com GPU
Use Python 3.11 e GPU CUDA se disponível (ou CPU, mais lento):
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate ; Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-lora.txt
python train_lora.py --data data/exemplo.jsonl --output-dir outputs/meu-adapter --max-steps 30
```
Substitua `data/exemplo.jsonl` por seu conjunto JSONL. Ajuste `--max-steps`, `--max-length` (padrão 256), `--batch-size` e `--learning-rate`. Use `--gradient-checkpointing` para economizar memória. Saída contém somente o adapter PEFT e tokenizer, não o checkpoint inteiro.

## Dados e privacidade
Cada linha JSONL deve ter `instruction` e `response` como strings não vazias. O exemplo em `data/exemplo.jsonl` é sintético e editável. **O repositório é público**: não envie nomes, conversas, credenciais, dados pessoais, dados de terceiros ou material confidencial. Dados enviados ao runner são processados pela infraestrutura do GitHub; use dados que você tem direito de usar. Faça uma cópia privada local antes de personalizar e verifique `git status` antes de publicar.

## Fundir e converter para GGUF
Treine e baixe o artifact. Em ambiente Python com os mesmos pins instalados, descompacte e funda adapter com a base exata:
```bash
python merge_lora.py --adapter outputs/meu-adapter --output outputs/merged
```
Isso grava um checkpoint Transformers fundido em `outputs/merged`, sem tocar na base Hugging Face original. Depois use **o conversor já existente** em `CONVERSAO.md`/Actions, apontando explicitamente ao caminho `outputs/merged` (não ao id Hugging Face da base), e quantize o GGUF gerado conforme as instruções. Para o runner hosted do workflow existente, copie os arquivos fundidos para o local de entrada que a conversão espera em uma branch/execução separada; não misture seu resultado com o workflow padrão da base original. Conversão GGUF requer espaço e memória extras; faça localmente/Colab se o runner não suportar.

> O workflow de conversão existente continua sempre baseado no checkpoint original. Alterar `configuration_qwen2.py` ou `modeling_qwen2.py` não treina nem altera pesos. Não há publicação automática de pesos/GGUF fine-tuned neste workflow.

## Modelo e reprodutibilidade
O treino baixa `Mikael6767/Qwen2.5-0.5B-Instruct-uncensored` em revisão imutável `67838374555da944ddbf5501703843685ac040cc` via Transformers; não treina GGUF. Confira a licença e permissões do modelo e dados antes de redistribuir adapter, checkpoint fundido ou GGUF. Dependências fixadas em `requirements-lora.txt`.
