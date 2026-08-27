# Arquitetura de Referencia (Shadow Mode)

## Objetivo
Executar o pipeline de triagem em paralelo ao fluxo real de telessaude, sem impactar atendimento, gerando evidencias para calibracao antes da ativacao assistida.

## Relacao com os cenarios Ax (escopo)

- A **matriz modular Ax** (`A1` … `A9` no runner) mede, offline, o efeito de cada bloco de features e do fallback; ver `QUALIFICATION_SCENARIO_MATRIX.md` e `run_modular_scenarios.py`.
- O **shadow mode** descrito neste documento e o experimento em `run_shadow_mode_experiment.py` simulam o **fluxo paralelo** (predicao + thresholds + metricas + explicacoes opcionais), alinhado operacionalmente ao cenario **A6** (pipeline completo com fallback), sem substituir o atendimento.
- **A0** (baseline humano) continua fora do runner: compara-se desempenho operacional humano vs sombra IA em producao quando houver dados de campo.

## Previa dos resultados (artefatos versionados)

**Modular (qualificacao Ax):** mesmo recorte que no README — ver `processed/experiments/modular_scenarios_summary.json` para A1/A3/A5/A6/A9 (macro-F1 entre **0.555** e **0.590** no snapshot atual; **A6** com **fallback_rate ≈ 0.123** sobre o **conjunto de teste** do split 80/20, nao sobre o `n_samples` inteiro).

**Shadow mode:** exemplo do arquivo `processed/experiments/shadow_mode_metrics.json` — `n_samples=1580`, `n_classes=24`, `threshold=0.35`, `low_confidence_threshold=0.25`, `top_k=3`, `fallback_rate≈0.97`, `macro_f1≈0.01` no snapshot versionado (configuracao e rotulo/espaco de classes podem diferir do holdout modular; rerodar o experimento atualiza os JSONs).

## Fluxo Server-Side (5 blocos)
1. **Ingestao de caso**
   - Entrada: descricao clinica + metadados minimos.
   - Saida: evento versionado (`case_id`, timestamp, payload bruto).
2. **Extracao semantica (SLM)**
   - Extrai sintomas, sinais, contexto, hipoteses e candidatos CIAP.
   - Obriga saida JSON schema-validado.
3. **Normalizacao ontologica**
   - Canoniza codigos CIAP-2 (e CID-10 opcional).
   - Marca inconsistencias, ambiguidade e campos ausentes.
4. **Classificacao**
   - Prediz especialidade(s) e CIAP sugeridos por modelo supervisionado.
   - Aplica thresholds por tarefa + fallback `"Sem sugestao"` para baixa confianca.
5. **Observabilidade e avaliacao**
   - Registra score por classe, latencia, consistencia entre execucoes e json validity.
   - Compara com desfecho clinico para avaliacao offline.

## Contrato minimo de saida (modelo de decisao)
```json
{
  "case_id": "string",
  "specialty_suggestions": ["Neurologia Adulto"],
  "ciap_suggestions": ["N01", "A04"],
  "fallback": false,
  "fallback_reason": null,
  "scores": {
    "specialty": {"Neurologia Adulto": 0.72},
    "ciap": {"N01": 0.66, "A04": 0.52}
  },
  "thresholds": {
    "specialty": 0.35,
    "ciap": 0.30,
    "low_confidence": 0.25
  }
}
```

## Politica de fallback recomendada
- Se `max_prob < low_confidence_threshold`: retornar `"Sem sugestao"`.
- Se nenhuma classe superar `threshold`: retornar `"Sem sugestao"`.
- Nunca forcar classe "default" em shadow mode.

## SLOs iniciais sugeridos para go/no-go
- `valid_json_rate >= 99%`
- `fallback_rate` estavel (monitorar por unidade/turno)
- `macro_f1` e `recall@k` acima da baseline vigente
- `latency_p95` dentro do limite operacional do sistema

