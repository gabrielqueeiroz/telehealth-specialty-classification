# Testes de McNemar — holdout de especialidade

**Coorte:** `split_20260529_193236` · **n = 1.315** · **14 classes**

Comparação pareada por acerto/erro (predição vs. rótulo humano). McNemar com correção de continuidade. Bonferroni aplicado **dentro de cada grupo** (α = 0,05).

**Melhor QLoRA (G3/G4):** Qwen2.5-3B + QLoRA (macro-F1 = 0.626 no holdout).

G1 e G3 (somente SLM) usam `mcnemar_holdout_results.json`. G2 e G4 contra o baseline clássico **retido** usam [`../specialty_rf_random_holdout/tfidf_rf_final/mcnemar_g2_g4.json`](../specialty_rf_random_holdout/tfidf_rf_final/mcnemar_g2_g4.json) (TF-IDF textual). Os pares históricos contra o RF com indicadores CIAP permanecem em `mcnemar_holdout_results.json` / `G2_historical` / `G4_historical`.

---

## G1 — Impacto do QLoRA (base vs fine-tuned)

### Qwen2.5-3B-Instruct (base) vs. Qwen2.5-3B + QLoRA

| Métrica | Qwen2.5-3B-Instruct (base) | Qwen2.5-3B + QLoRA |
|---------|------------------:|------------------:|
| Accuracy | 57.6% | 74.1% |

| Célula | n | Interpretação |
|--------|--:|---------------|
| Ambos corretos | 731 | — |
| Só A correto | 27 | discordante |
| Só B correto | 243 | discordante |
| Ambos errados | 314 | — |

- χ² = 171.204
- p = 4.039e-39
- p (Bonferroni no grupo) = 1.212e-38
- Significativo (α=0,05): sim
- Significativo (Bonferroni): sim
- Melhor accuracy: **Qwen2.5-3B + QLoRA**
- Nota: Par qwen25_3b_base → qwen25_3b_qlora. Bonferroni: 3 testes.

### Gemma-2-2B-Instruct (base) vs. Gemma-2-2B + QLoRA

| Métrica | Gemma-2-2B-Instruct (base) | Gemma-2-2B + QLoRA |
|---------|------------------:|------------------:|
| Accuracy | 71.9% | 69.7% |

| Célula | n | Interpretação |
|--------|--:|---------------|
| Ambos corretos | 805 | — |
| Só A correto | 141 | discordante |
| Só B correto | 111 | discordante |
| Ambos errados | 258 | — |

- χ² = 3.337
- p = 0.06773
- p (Bonferroni no grupo) = 0.2032
- Significativo (α=0,05): não
- Significativo (Bonferroni): não
- Melhor accuracy: **Gemma-2-2B-Instruct (base)**
- Nota: Par gemma2_2b_base → gemma2_2b_qlora. Bonferroni: 3 testes.

### Phi-3.5-mini-instruct (base) vs. Phi-3.5-mini + QLoRA

| Métrica | Phi-3.5-mini-instruct (base) | Phi-3.5-mini + QLoRA |
|---------|------------------:|------------------:|
| Accuracy | 64.0% | 64.1% |

| Célula | n | Interpretação |
|--------|--:|---------------|
| Ambos corretos | 826 | — |
| Só A correto | 15 | discordante |
| Só B correto | 17 | discordante |
| Ambos errados | 457 | — |

- χ² = 0.031
- p = 0.8597
- p (Bonferroni no grupo) = 1
- Significativo (α=0,05): não
- Significativo (Bonferroni): não
- Melhor accuracy: **Phi-3.5-mini + QLoRA**
- Nota: Par phi35_mini_base → phi35_mini_qlora. Bonferroni: 3 testes.

## G2 — SLM de referência vs baseline clássico

### Qwen2.5-7B-Instruct (baseline GGUF) vs. TF-IDF + Random Forest (text-only)

Fonte: `tfidf_rf_final/mcnemar_g2_g4.json` (`G2`).

| Métrica | Qwen2.5-7B-Instruct (baseline GGUF) | TF-IDF + Random Forest |
|---------|------------------:|------------------:|
| Accuracy | 77.6% | 74.2% |

| Célula | n | Interpretação |
|--------|--:|---------------|
| Ambos corretos | 787 | — |
| Só A correto | 234 | discordante |
| Só B correto | 189 | discordante |
| Ambos errados | 105 | — |

- χ² = 4.577
- p = 0.03241
- Significativo (α=0,05): sim
- Melhor accuracy: **Qwen2.5-7B-Instruct (baseline GGUF)**

## G3 — Melhor QLoRA vs Qwen2.5-7B baseline

### Qwen2.5-3B + QLoRA vs. Qwen2.5-7B-Instruct (baseline GGUF)

| Métrica | Qwen2.5-3B + QLoRA | Qwen2.5-7B-Instruct (baseline GGUF) |
|---------|------------------:|------------------:|
| Accuracy | 74.1% | 77.6% |

| Célula | n | Interpretação |
|--------|--:|---------------|
| Ambos corretos | 878 | — |
| Só A correto | 96 | discordante |
| Só B correto | 143 | discordante |
| Ambos errados | 198 | — |

- χ² = 8.854
- p = 0.002925
- p (Bonferroni no grupo) = 0.002925
- Significativo (α=0,05): sim
- Significativo (Bonferroni): sim
- Melhor accuracy: **Qwen2.5-7B-Instruct (baseline GGUF)**
- Nota: Seleção do melhor QLoRA por macro-F1 pré-especificada no holdout.

## G4 — Melhor QLoRA vs baseline clássico

### Qwen2.5-3B + QLoRA vs. TF-IDF + Random Forest (text-only)

Fonte: `tfidf_rf_final/mcnemar_g2_g4.json` (`G4`).

| Métrica | Qwen2.5-3B + QLoRA | TF-IDF + Random Forest |
|---------|------------------:|------------------:|
| Accuracy | 74.1% | 74.2% |

| Célula | n | Interpretação |
|--------|--:|---------------|
| Ambos corretos | 756 | — |
| Só A correto | 218 | discordante |
| Só B correto | 220 | discordante |
| Ambos errados | 121 | — |

- χ² = 0.002
- p = 0.962
- Significativo (α=0,05): não
- Melhor accuracy (empate estatístico): **TF-IDF-only + Random Forest** (diferença de 2 casos)
