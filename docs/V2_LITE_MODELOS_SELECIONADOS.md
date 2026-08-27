# v2-lite - Modelos Selecionados para Execucao

## Hardware considerado
- CPU: AMD Ryzen 7 5800H
- GPU: RTX 3060 (6GB VRAM)
- RAM: 16GB
- Disco livre: ~70GB

## Selecionados para fase ativa (v2 pivot)
Como esses modelos ja aparecem no historico do v1, a fase ativa da v2 passa a ser:
- estudo `base vs base+LoRA` (sem repetir benchmark base completo);
- estudo operacional `CPU vs GPU` no melhor candidato.

Modelos-alvo recomendados para LoRA:
- `Qwen2.5-3B-Instruct-Q4_K_M.gguf`
- `Phi-3.5-mini-instruct-Q4_K_M.gguf`

Justificativa baseada no v1:
- `Qwen2.5-3B` possui relatorio versionado com boa consistencia (`consistency_jaccard_mean` alto) e controle de alucinacao conhecido, servindo como candidato principal para ajuste fino;
- `Phi-3.5-mini` entra como segundo candidato pela relacao qualidade/eficiencia no hardware local e comparabilidade historica de familia.

Modelo de validacao operacional (CPU vs GPU):
- melhor modelo base da etapa anterior (prioridade inicial: `Qwen2.5-3B-Instruct-Q4_K_M.gguf`).

## Referencia historica (nao entra no ranking principal)
- `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf`

## Fora de escopo desta rodada local
- Qwen3.6 27B
- Qwen3.6 35B-A3B

Motivo: alto risco de gargalo com 6GB VRAM e 16GB RAM na execucao local.

## Regras de passagem (smoke -> full)
### Smoke (obrigatorio)
- 5% a 10% dos casos por modelo
- sem erro de inferencia
- schema de metricas completo
- latencia dentro de limite preliminar

### Full
- executar apenas modelos aprovados no smoke
- manter mesmas condicoes do v1 para comparabilidade

## Criterio de decisao na fase ativa
1. ganho em `macro_f1` e `critical_recall_macro` no `base+LoRA` vs `base`
2. nao piora relevante de `fallback_rate`
3. reducao de latencia no estudo CPU vs GPU sem degradar metricas de qualidade
