# Qwen2.5 0.5B uncensored — código e GGUF

Este projeto contém cópias dos arquivos de arquitetura Qwen2 da biblioteca Transformers: `modeling_qwen2.py` e `configuration_qwen2.py`. Eles dependem do restante da biblioteca Transformers e não são um projeto isolado. Origem: https://github.com/huggingface/transformers/tree/1154647c320d3e83cc0ab4a2e74996c97e57f592/src/transformers/models/qwen2 . Licença Apache 2.0 em LICENSE-transformers. Para acessar o código completo da biblioteca Transformers, veja o fork: https://github.com/mikael8367/transformers (fork de https://github.com/huggingface/transformers).

Os dois arquivos de arquitetura são editáveis, mas o workflow padrão de conversão **não os executa**: ele usa o conversor do llama.cpp. Alterar esses arquivos não altera os pesos e não altera automaticamente o GGUF.

## Conversão

O GitHub Actions baixa o checkpoint Transformers público em https://huggingface.co/Mikael6767/Qwen2.5-0.5B-Instruct-uncensored na revisão 67838374555da944ddbf5501703843685ac040cc, converte para F16 e quantiza para Q4_K_M com llama.cpp. Em seguida publica o resultado numa release. O arquivo dos pesos não está neste repositório. O modelo uncensored é um checkpoint público copiado de thirdeyeai, não um modelo treinado neste projeto. Veja a licença e detalhes no repositório do modelo.

Para rodar de novo: Actions → Converter GGUF → Run workflow. A conversão usa runners do GitHub e depende das regras e disponibilidade da conta. Caso falhe, confira o log em Actions. Cada execução bem-sucedida cria uma release separada.
