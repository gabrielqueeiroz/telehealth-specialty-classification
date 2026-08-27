# Matriz de Cenarios (Qualificacao)

Escopo recomendado: **6 cenarios principais** (A0, A1, A3, A5, A6, A9).
Objetivo: demonstrar impacto modular com foco em valor tecnico + operacional para shadow mode.

## Escopo atacado no codigo (vs matriz completa)

- **No runner modular** (`run_modular_scenarios.py`) estao implementados **A1, A3, A5, A6, A9** (mesmo dataset, mesmo split, ablacoes de texto / ontologia CIAP / contexto tabular / fallback).
- **A0** permanece conceitual (baseline humano legado): metricas operacionais (tempo de espera, aderencia de encaminhamento), nao o mesmo script de holdout dos cenarios A1+.
- Cenarios **A2, A4, A7** e a matriz estendida aparecem em *Trabalho futuro* abaixo; nao bloqueiam a qualificacao atual.

## Previa dos resultados (ultimo summary versionado)

Fonte: `teleconsultations/processed/experiments/modular_scenarios_summary.json`. **n_samples=1580** e o dataset completo; **accuracy** / **F1** sao metricas do **bloco de teste** (20% estratificado). **fallback_rate** no A6 e calculada **apenas sobre o teste** (39 de ~316 linhas ≈ 0.123). **n_classes=18**, TF-IDF ate **8000** features de texto.

| ID | Descricao resumida | acc | macro-F1 | w-F1 | fallback rate |
|----|--------------------|-----|----------|------|-----------------|
| A1 | Texto puro | 0.756 | 0.555 | 0.723 | 0.000 |
| A3 | Texto + CIAP | 0.766 | 0.568 | 0.732 | 0.000 |
| A5 | Texto + CIAP + contexto | 0.782 | 0.578 | 0.744 | 0.000 |
| A6 | Igual A5 + fallback | 0.782 | 0.578 | 0.744 | 0.123 |
| A9 | Texto + contexto (sem ontologia) | 0.782 | 0.590 | 0.750 | 0.000 |

**A6:** 39 fallbacks no teste (`threshold` 0.2, `low_confidence_threshold` 0.25). Contagens de features no JSON: A3/A5/A6 usam **25** features de ontologia; A5/A6/A9 usam **99** de contexto.

## Tabela de cenarios

- `A0` Baseline humano legado
  - **Hipotese:** pipeline IA supera/iguala referencia historica em tempo e qualidade.
  - **Metrica primaria:** tempo medio de espera, taxa de encaminhamento aderente.
  - **Secundarias:** distribuicao de especialidades, cobertura.
  - **Criterio de sucesso:** ganho operacional sem piora clinica relevante.

- `A1` Texto puro monolitico (sem ontologia, sem contexto, sem fallback)
  - **Hipotese:** baseline tecnico simples tem desempenho moderado, porem menor robustez.
  - **Primaria:** macro-F1.
  - **Secundarias:** weighted-F1, recall@k.
  - **Sucesso:** baseline minimo para comparacao das ablations.

- `A3` Texto + ontologia (CIAP), sem contexto
  - **Hipotese:** ontologia intermediaria melhora consistencia e macro-F1.
  - **Primaria:** delta macro-F1 vs A1.
  - **Secundarias:** fallback-rate (se houver), erros por especialidade.
  - **Sucesso:** melhoria estatistica/pratica sobre A1.

- `A5` Pipeline desacoplado completo (texto + ontologia + contexto), sem fallback
  - **Hipotese:** integracao modular completa melhora discriminacao geral.
  - **Primaria:** macro-F1.
  - **Secundarias:** weighted-F1, accuracy.
  - **Sucesso:** melhor desempenho global entre cenarios sem fallback.

- `A6` Pipeline completo + fallback de confianca (`Sem sugestao`)
  - **Hipotese:** fallback reduz decisoes de baixa confianca e aumenta seguranca operacional.
  - **Primaria:** macro-F1 + fallback-rate (fronteira de operacao).
  - **Secundarias:** coverage efetiva, erro nos casos aceitos.
  - **Sucesso:** manter qualidade com fallback-rate dentro de meta (ex.: <=20%).

- `A9` Completo sem ontologia (texto + contexto)
  - **Hipotese:** remover ontologia reduz interpretabilidade e performance.
  - **Primaria:** delta macro-F1 vs A5.
  - **Secundarias:** mudanca de confusoes entre classes proximas.
  - **Sucesso:** evidenciar contribuicao marginal da camada ontologica.

## Trabalho futuro (nao bloquear qualificacao)

- `A2` Texto + contexto
- `A4` Texto + ontologia + contexto acoplado
- `A7` Hibrido local-central (forte para evolucao e patente)
- Matriz completa 13 cenarios
- Benchmark SLM completo multi-modelo (tiny/qwen/phi/llama) com metricas de extracao semantica.

## Protocolos comuns a todos os cenarios

- Mesmo split estratificado e seed fixa.
- Mesma normalizacao de especialidades (18 classes atuais).
- Relatorio por cenario com:
  - macro-F1, weighted-F1, accuracy
  - fallback-rate (quando aplicavel)
  - parametros de threshold/low-confidence
  - timestamp e hash de configuracao.

