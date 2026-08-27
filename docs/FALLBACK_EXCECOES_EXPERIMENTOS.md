# Fallback e tratamento de exceções nos experimentos

Documento de apoio à redação da dissertação.  
**Artefatos relacionados:** `docs/tabela_fallback_excecoes_experimentos.tex` (tabelas LaTeX `\ref{tab:fallback-excecoes-experimentos}` e `\ref{tab:fallback-parametros-pipelines}`).

**Implementação de referência:** `teleconsultations/inference.py`, `run_shadow_mode_experiment.py`, `run_modular_scenarios.py`, `train_lora_hf.py`, `operational_explain.py`, `dataset.py`, `SHADOW_MODE_ARCHITECTURE.md`, `docs/EXPERIMENTOS.md`.

---

## 1. Síntese para texto corrido (copiar e adaptar)

Os experimentos de classificação de especialidade adotam uma política explícita de **abstenção** quando a confiança do modelo é insuficiente, em vez de forçar uma classe arbitrária. No pipeline clássico (*shadow mode* e cenário modular A6), as probabilidades da floresta aleatória passam por dois limiares: se a probabilidade máxima for inferior a τ_baixa (0,25 no *shadow mode*), ou se nenhuma classe atingir τ (0,35 no *shadow mode*; 0,20 no cenário A6), a saída registrada é **“Sem sugestão”**. Quando há confiança suficiente, até *k* = 3 especialidades podem ser listadas, ordenadas por probabilidade decrescente.

No modo **gerativo** (SLM e SLM+LoRA), a especialidade é extraída do texto gerado por normalização e correspondência ao vocabulário do conjunto de teste; falhas de parse ou geração vazia resultam na mesma abstenção. Complementarmente, uma camada de **explicabilidade operacional leve** marca casos para revisão humana quando há ambiguidade entre classes, baixa confiança em especialidades consideradas críticas (Cardiologia e Neurologia) ou predição nessas classes no modo gerativo (política conservadora de escalação).

Na **preparação dos dados**, registros sem status concluído, sem texto clínico consolidado ou com suporte inferior a cinco exemplos por classe são excluídos; listas de especialidades malformadas são recuperadas por regras de *fallback* (separador “;”), e variantes administrativas são fundidas via mapa de normalização. Os *runners* de experimento incluem ainda guardas de **vazamento temporal** (*leakage guard*, com modo estrito que aborta a execução), validação de *splits* temporais e tratamento de divisão por zero nas métricas (`zero_division=0`). A ablação documentada (cenário C4 / A6 versus demais cenários modulares) permite comparar desempenho preditivo com e sem abstenção, monitorando a taxa de *fallback* (`fallback_rate`) como indicador de segurança operacional.

---

## 2. Fallback de decisão — “Sem sugestão”

| # | Condição | Comportamento | Onde |
|---|----------|---------------|------|
| 1 | Vetor de probabilidades vazio | `Sem sugestão` | `inference.suggest_labels_with_threshold` |
| 2 | `max(prob) < low_confidence_threshold` | Abstenção | Shadow mode, A6 |
| 3 | Nenhuma classe com `prob ≥ threshold` | Abstenção | Shadow mode, A6 |
| 4 | Caso contrário | 1 a *k* rótulos por confiança | `top_k` padrão = 3 |
| 5 | Geração vazia ou rótulo não reconhecido | `Sem sugestão` | `train_lora_hf._extract_label` |
| 6 | `max_conf < fallback_threshold` (se > 0) | Predição = abstenção | `run_lora_embedding_rf_experiment.py` |

**Princípio (shadow mode):** não impor classe *default* quando a evidência é fraca (`SHADOW_MODE_ARCHITECTURE.md`).

### Parâmetros padrão por pipeline

| Pipeline | threshold (τ) | low_confidence (τ_baixa) | top_k | Fallback ativo? |
|----------|---------------|--------------------------|-------|-----------------|
| Shadow mode (RF) | 0,35 | 0,25 | 3 | Sim |
| Modular A6 | 0,20 | 0,25 | 3 | Sim |
| Modular A1, A3, A5, A9 | — | — | — | Não |
| LoRA + embeddings + RF | — | — | — | Opcional (`--fallback-threshold`, default 0) |
| SLM / LoRA (geração) | — | — | 1 (parse) | Sim (via parse) |

---

## 3. Política operacional (revisão humana)

Aplicada com `--operational-explain` no *shadow mode* e no modo gerativo.

### Modo probabilístico (RF)

- **risk_flags:** `low_confidence`, `high_ambiguity`, `critical_class_low_confidence`, `fallback_triggered`, margens apertadas entre candidatos críticos no top-3.
- **block_for_human_review:** quando margens top-1/top-2 ou top-2/top-3 são pequenas (padrão: 0,12) ou top-1 crítico fica abaixo de 0,55 de confiança.

### Modo gerativo

- Fallback → `fallback_requires_human_routing`.
- Predição em classe crítica → `critical_specialty_escalation_policy` (revisão obrigatória; desligável com `--no-critical-escalation` apenas para testes).

**Classes críticas usuais:** Cardiologia, Neurologia (configurável via `--critical-classes`).

---

## 4. Pré-processamento e dados

| Situação | Fallback / tratamento |
|----------|------------------------|
| `medicalspecialty` fora do padrão `literal_eval` | Split por `;` |
| Primeira especialidade no build v2 | Split por `;` se parse falhar |
| Variantes de rótulo (ex.: Teleodontologia) | `SPECIALTY_NORMALIZATION_MAP` → Odontologia |
| “Neurologia” sem faixa etária (`split_unspecified_neurology`) | Heurística pediátrica no texto → Pediátrica; senão Adulto |
| Registro sem `completed`, sem texto ou classe rara | Exclusão (`min_label_count=5`) |
| Leitura Parquet indisponível | Fallback para CSV (`load_internal`) |

---

## 5. Exceções e guardas nos experimentos

| Tipo | Gatilho | Efeito |
|------|---------|--------|
| Leakage guard | `--strict-leakage-check` + relatório não OK | Aborta experimento |
| Split temporal | Poucos registros ou `test_size` inválido | `ValueError` |
| Features CIAP vazias | Pré-processamento sem códigos | `RuntimeError` |
| Cenário modular sem features | Configuração inválida | `RuntimeError` |
| Métricas sklearn | Classe sem suporte no fold | `zero_division=0` |
| Recall em classes críticas | Predição = fallback / índice inválido | Máscara antes do cálculo |
| Dependências LoRA ausentes | Import falhou | `RuntimeError` com instrução de instalação |
| CUDA indisponível | Treino/inferência LoRA | Uso de CPU |
| SHAP JSON inválido (LoRA+RF) | Parse de explicação | Listas vazias na narrativa |

**Calibração opcional** (`CalibratedClassifierCV` no LoRA+RF) ajusta probabilidades; não substitui a política de abstenção.

**Varredura de limiares:** `--threshold-grid` no *shadow mode* (ex.: 0,15–0,35) para trade-off macro-F1 × `fallback_rate`.

---

## 6. Cenários experimentais e ablações

| ID | Fallback na decisão | Papel |
|----|---------------------|-------|
| A1, A3, A5, A9 | Não | Baseline / ablações modulares |
| A6 | Sim | Único modular com abstenção (≈12,3% *fallback* no teste na última rodada documentada) |
| Shadow mode | Sim | Baseline principal de classificação |
| C4 (documentado) | Com vs. sem | Medir risco operacional |

---

## 7. Inclusão no LaTeX

```latex
% No preâmbulo (se ainda não houver):
% \usepackage{booktabs}

\input{docs/tabela_fallback_excecoes_experimentos.tex}
```

Parágrafo sugerido: ver **Seção 1** deste arquivo.

---

## 8. Regeneração / rastreio

- Código: `teleconsultations/` (lista na introdução).
- Documentação operacional: `docs/EXPERIMENTOS.md`, `teleconsultations/QUALIFICATION_SCENARIO_MATRIX.md`.
- Métricas de *fallback*: campo `fallback_rate` em `shadow_mode_metrics.json` e sumários modulares.

*Gerado para o repositório aps-poc; alinhar números de τ com a rodada congelada citada na dissertação.*
