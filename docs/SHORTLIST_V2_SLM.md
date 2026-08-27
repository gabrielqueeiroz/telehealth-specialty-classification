# Shortlist v2 - Modelos Recentes (Sem LoRA)

## Objetivo
Definir candidatos iniciais para a triagem `v2_latest_slm` antes do treino LoRA.

## Candidatos priorizados
1. `Qwen/Qwen3.6-27B`
- Motivo: versao recente da familia Qwen3.6, potencialmente melhor custo/desempenho que variantes maiores.

2. `Qwen/Qwen3.6-35B-A3B`
- Motivo: release recente com MoE e 3B ativos; forte referencia de estado da arte recente da familia.

3. `HuggingFaceTB/SmolLM3-3B`
- Motivo: modelo compacto (3B), multilingual com suporte explicito a portugues, bom candidato de eficiencia.

4. `Qwen/Qwen3.5-9B`
- Motivo: baseline intermediario da familia Qwen para medir ganho incremental de 3.5 -> 3.6.

5. `meta-llama/Llama-3.2-3B-Instruct` (trilha Llama)
- Motivo: manter comparabilidade com familia Llama presente no benchmark historico e avaliar melhoria de geracao.

6. `microsoft/Phi-4-mini-instruct` (trilha Phi)
- Motivo: manter comparabilidade com familia Phi, com potencial de melhor eficiencia em ambiente restrito.

> Observacao: IDs finais devem ser confirmados no momento da execucao (modelo/revision exatos no Hub).

## Posicao do TinyLlama no protocolo
- TinyLlama permanece como **baseline de referencia historica/eficiencia** (via resultados ja registrados no v1).
- Nao entra na shortlist principal `v2_latest_slm` para evitar misturar "latest oficial" com trilha historica.
- Se necessario, executar trilha separada `v2_tinyllama_exploratorio` apenas para analise de sensibilidade.

## Protocolo de execucao da triagem (sem LoRA)
- usar mesmo snapshot de dados do v1;
- manter validacao `temporal_holdout`;
- medir pacote minimo:
  - `macro_f1`, `weighted_f1`, `top3_accuracy`, `kappa`,
  - `brier_score`, `critical_recall_macro`,
  - `fallback_rate`,
  - `latency_p50_ms`, `latency_p95_ms`.

## Criterio para selecionar top-2 para LoRA
- ordenar por:
  1) `macro_f1` (desc),
  2) `critical_recall_macro` (desc),
  3) `fallback_rate` (asc),
  4) `latency_p95_ms` (asc).

## Fontes usadas na curadoria (rodada atual)
- [Qwen3.6 repo oficial](https://github.com/QwenLM/Qwen3.6)
- [Qwen/Qwen3.6-35B-A3B no Hugging Face](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)
- [Hugging Face blog SmolLM3](https://huggingface.co/blog/smollm3)
- [HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B)

## Proximo passo
Executar triagem sem LoRA dos 6 candidatos e preencher `docs/MATRIZ_RESULTADOS_RODADA.md`.
