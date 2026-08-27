# Checklist de Rodada de Experimento (SLM + LoRA)

## Objetivo da rodada
Comparar modelos SLM recentes com baseline congelado e medir o ganho real de LoRA no contexto de classificacao de teleconsultas.

## Estrategia recomendada (custo x beneficio)
1. Rodar todos os candidatos **sem LoRA** (triagem inicial).
2. Selecionar os **2 melhores** por qualidade + custo.
3. Rodar somente esses 2 com **LoRA**.
4. Comparar cada modelo em pares: `base` vs `base+LoRA`.
5. Promover para E2E apenas o melhor par.

## Por que nao treinar LoRA em todos logo de inicio
- reduz custo computacional e tempo de experimento;
- evita overfitting exploratorio em muitos modelos;
- mantem foco em modelos com maior potencial real para producao.

## Matriz de cenarios da rodada
- `S0`: baseline congelado atual (referencia historica)
- `S1..Sn`: modelos recentes sem LoRA
- `L1..Lk`: top-k modelos com LoRA (k=2 recomendado)
- `E2E`: melhor candidato final em shadow mode com dados reais

## Criterios de sucesso
- `macro_f1` >= baseline
- `weighted_f1` >= baseline
- `fallback_rate` <= baseline (ou justificativa clinica clara)
- latencia e memoria dentro do limite operacional
- estabilidade em validacao temporal (nao apenas random)

## Criterio para usar LoRA como classificador principal
Pode ser classificador principal se:
- ganho consistente em pelo menos 2 modos de validacao;
- melhora ou mantem fallback_rate;
- nao aumenta risco em classes criticas;
- custo operacional viavel;
- desempenho reproduzivel em nova rodada.

## Checklist operacional
- [ ] Congelar snapshot de dados e splits.
- [ ] Registrar lista de modelos candidatos e revisoes HF.
- [ ] Rodar smoke test (escopo reduzido) para validar pipeline e evitar falhas caras.
- [ ] Executar benchmark sem LoRA para todos os candidatos.
- [ ] Ranquear candidatos por macro_f1, fallback_rate, latencia.
- [ ] Selecionar top-2 para treino LoRA.
- [ ] Rodar treino LoRA (hiperparametros versionados).
- [ ] Comparar `sem LoRA` vs `com LoRA` por modelo.
- [ ] Escolher melhor candidato para E2E em shadow mode.
- [ ] Gerar relatorio final da rodada.

## Gate de execucao recomendado (smoke -> full)
### Fase 0 - Smoke test obrigatorio
- objetivo: detectar erros de integracao antes da rodada completa;
- escopo: subconjunto pequeno de casos (ex.: 5% a 10% do volume) e 1 execucao por modelo;
- criterio de passagem:
  - sem erro de inferencia/parsing;
  - metricas geradas com schema completo;
  - latencia dentro de limite aceitavel preliminar;
  - artefatos gravados no diretorio correto.

### Fase 1 - Execucao completa
- rodar somente modelos que passaram na Fase 0;
- manter as mesmas condicoes do v1 (split/metricas/thresholds) para comparabilidade.

## Template de registro por execucao
- `experiment_id`:
- `data_snapshot`:
- `model_name`:
- `model_revision`:
- `lora_enabled`:
- `lora_params`:
- `validation_mode`:
- `metrics`:
- `resource_profile`:
- `decision`:

## Versionamento e rastreabilidade (v1, v2, ...)
- Nunca sobrescrever artefatos da rodada anterior.
- Salvar cada rodada em pasta dedicada:
  - `teleconsultations/processed/experiments/v1_baseline_congelado/`
  - `teleconsultations/processed/experiments/v2_latest_slm/`
  - `teleconsultations/processed/experiments/v2_latest_slm_lora/`
- Registrar cada rodada em:
  - `teleconsultations/processed/experiments/experiment_registry.json`
- Para congelamento oficial de codigo, usar tag Git anotada no commit da rodada:
  - exemplo: `v1-baseline-congelado`
- Branch nova e opcional; recomendada apenas para desenvolvimento paralelo, nao para snapshot.
- Novo repositorio nao e necessario neste momento.
