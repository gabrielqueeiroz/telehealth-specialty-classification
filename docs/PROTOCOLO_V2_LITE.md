# Protocolo v2-lite (Qualificacao)

## Objetivo
Validar se ha ganho real sobre `v1_baseline_congelado` com baixo risco operacional, usando:
- LoRA em candidatos ja validados no v1;
- comparacao CPU vs GPU para justificativa de infraestrutura.

## Escopo enxuto
- sem repeticao de benchmark base completo dos mesmos modelos do v1;
- 2 fases:
  1) LoRA em 1-2 candidatos prioritarios;
  2) CPU vs GPU no melhor candidato.
- baseline comparativo: `v1_baseline_congelado`.

## Candidatos da fase ativa (hardware atual)
- `Qwen2.5-3B-Instruct-Q4_K_M.gguf` (LoRA candidato 1)
- `Phi-3.5-mini-instruct-Q4_K_M.gguf` (LoRA candidato 2)

Baseline de referencia:
- `v1_baseline_congelado` (sem rerun base dos mesmos modelos).

## Ordem recomendada de execucao
1. smoke LoRA (qwen2.5-3b)
2. full LoRA (qwen2.5-3b)
3. smoke LoRA (phi-3.5-mini)
4. full LoRA (phi-3.5-mini)
5. CPU vs GPU no melhor resultado

## Condicoes fixas (comparabilidade)
- mesmo snapshot de dados do v1;
- mesmo split `temporal_holdout`;
- mesmos thresholds iniciais (`threshold=0.35`, `low_confidence_threshold=0.25`);
- mesmas classes criticas (`Cardiologia,Neurologia`).

## Metricas obrigatorias
- Qualidade: `macro_f1`, `weighted_f1`, `top3_accuracy`, `cohen_kappa`, `brier_score`
- Seguranca: `critical_recall_macro`, `fallback_rate`
- Operacao: `latency_p50_ms`, `latency_p95_ms`

## Plano de execucao
### Fase 0 - Smoke
- executar 5% a 10% dos casos por modelo;
- criterio de passagem:
  - sem erro de inferencia/parsing,
  - schema completo de metricas,
  - artefatos salvos no diretorio versionado.

### Fase 1 - LoRA (base vs base+LoRA)
- rodar somente candidatos aprovados no smoke;
- comparar cada modelo em pares: `base` vs `base+LoRA`.

### Fase 2 - CPU vs GPU (melhor modelo da fase 1)
- repetir experimento com mesma configuracao em CPU e GPU;
- esperar qualidade semelhante e diferenca principal em latencia.

## Regras de decisao
- Promover novo candidato somente se:
  - `macro_f1` >= v1 e sem piora relevante em `critical_recall_macro`;
  - `fallback_rate` nao piora sem justificativa clinica;
  - latencia operacional aceitavel.
- Se nao houver ganho consistente, manter `v1_baseline_congelado`.

## Entregaveis da rodada
- artefatos em `teleconsultations/processed/experiments/v2_latest_slm/`
- comparativo final em `docs/MATRIZ_RESULTADOS_RODADA.md`
- decisao final registrada em `teleconsultations/processed/experiments/experiment_registry.json`

## Protocolo minimo de validacao (pipeline final)

Objetivo: ter um gate simples de **go/no-go** para qualificacao, cobrindo qualidade, seguranca, operacao e legibilidade.

### 1) Sanidade tecnica (obrigatorio)
- [ ] Run termina com `exit_code=0`.
- [ ] Arquivos gerados: `*_metrics.json`, `*_predictions.csv`, `*_run_record.json`.
- [ ] Sem erro de parse de saida (predicoes fora do conjunto de classes ou `Sem sugestao` artificial por bug).
- [ ] `experiment_id`, `mode`, `started_at`, `finished_at` preenchidos.

### 2) Qualidade minima (go/no-go)
- [ ] `macro_f1` do candidato >= baseline definido para rodada.
- [ ] `critical_recall_macro` nao piora de forma relevante (ou melhora).
- [ ] `fallback_rate` nao piora sem justificativa clinica.
- [ ] Resultado reproduzido em ao menos 1 rerun curto (smoke ou reeval).

### 3) Operacao minima (go/no-go)
- [ ] `latency_p95_ms` dentro do teto operacional acordado.
- [ ] Memoria/telemetria sem sinais de degradacao critica (OOM, throttling severo, travas).
- [ ] Comparacao `cpu_vs_gpu` documentada para o candidato final (qualidade + latencia).

### 4) Legibilidade minima para usuario final
- [ ] Saida final inclui especialidade sugerida + nivel de confianca (ou proxy acordado).
- [ ] Justificativa textual curta baseada no caso (sem inventar informacao ausente).
- [ ] Regra de fallback explicita: quando encaminhar para revisao humana.

### 5) Amostragem manual (controle rapido)
- [ ] Revisar manualmente 20 casos: 10 acertos e 10 erros/discordancias.
- [ ] Registrar padroes de erro (classe critica, ambiguidade, texto incompleto).
- [ ] Confirmar que nao ha regressao clinicamente sensivel em classes criticas.

### 6) Decisao final da rodada
- [ ] **GO**: promove candidato para proxima fase (ou apresentacao) se todos os gates obrigatorios passarem.
- [ ] **NO-GO**: manter baseline/candidato anterior e registrar causa principal (modelo, parser, infraestrutura ou dados).
- [ ] Registrar decisao em `docs/MATRIZ_RESULTADOS_RODADA.md` com justificativa de 3-5 linhas.
