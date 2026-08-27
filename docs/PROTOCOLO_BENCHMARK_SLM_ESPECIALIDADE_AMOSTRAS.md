# Benchmark SLM — classificação de especialidade (amostras)

Coorte **v2-stable**: `registration_datetime >= 2025-01-01`, `status=completed`, `min_label_count=5`, neurologia genérica repartida (Adulto/Pediátrica).

Rótulo **Reumatologia Adulto** (grafias canônicas; ver `SPECIALTY_NORMALIZATION_MAP` em `teleconsultations/dataset.py`).

Estratificação: proporcional por `specialty_label`, seed `42`, **mínimo 1 caso por especialidade** quando `n_amostra >= 19`.

## Vocabulário fechado (19 especialidades)

1. Cardiologia
2. Cirurgia Geral
3. Dermatologia
4. Endocrinologia
5. Estomaterapia
6. Gastroenterologia
7. Mastologia
8. Medicina de Família e Comunidade
9. Nefrologia
10. Neurocirurgia
11. Neurologia Adulto
12. Neurologia Pediátrica
13. Oftalmologia
14. Ortopedia e Traumatologia
15. Pediatria
16. Pneumologia
17. Psiquiatria
18. Reumatologia Adulto
19. Reumatologia Pediátrica

### Amostra estratificada — 120 solicitações

| # | Especialidade | n amostra | % amostra | n coorte v2-stable |
|---:|---|---:|---:|---:|
| 1 | Dermatologia | 20 | 16.7% | 294 |
| 2 | Oftalmologia | 17 | 14.2% | 254 |
| 3 | Cardiologia | 16 | 13.3% | 238 |
| 4 | Cirurgia Geral | 10 | 8.3% | 137 |
| 5 | Neurologia Pediátrica | 9 | 7.5% | 123 |
| 6 | Ortopedia e Traumatologia | 7 | 5.8% | 101 |
| 7 | Pediatria | 6 | 5.0% | 70 |
| 8 | Endocrinologia | 5 | 4.2% | 68 |
| 9 | Neurologia Adulto | 5 | 4.2% | 55 |
| 10 | Nefrologia | 4 | 3.3% | 42 |
| 11 | Gastroenterologia | 3 | 2.5% | 32 |
| 12 | Mastologia | 3 | 2.5% | 35 |
| 13 | Pneumologia | 3 | 2.5% | 37 |
| 14 | Psiquiatria | 3 | 2.5% | 34 |
| 15 | Reumatologia Adulto | 3 | 2.5% | 23 |
| 16 | Estomaterapia | 2 | 1.7% | 12 |
| 17 | Neurocirurgia | 2 | 1.7% | 19 |
| 18 | Medicina de Família e Comunidade | 1 | 0.8% | 6 |
| 19 | Reumatologia Pediátrica | 1 | 0.8% | 7 |
| | **Total** | **120** | **100%** | **1587** |

### Amostra estratificada — 50 solicitações

| # | Especialidade | n amostra | % amostra | n coorte v2-stable |
|---:|---|---:|---:|---:|
| 1 | Dermatologia | 7 | 14.0% | 294 |
| 2 | Cardiologia | 6 | 12.0% | 238 |
| 3 | Oftalmologia | 6 | 12.0% | 254 |
| 4 | Cirurgia Geral | 4 | 8.0% | 137 |
| 5 | Neurologia Pediátrica | 3 | 6.0% | 123 |
| 6 | Ortopedia e Traumatologia | 3 | 6.0% | 101 |
| 7 | Endocrinologia | 2 | 4.0% | 68 |
| 8 | Gastroenterologia | 2 | 4.0% | 32 |
| 9 | Mastologia | 2 | 4.0% | 35 |
| 10 | Nefrologia | 2 | 4.0% | 42 |
| 11 | Neurologia Adulto | 2 | 4.0% | 55 |
| 12 | Pediatria | 2 | 4.0% | 70 |
| 13 | Pneumologia | 2 | 4.0% | 37 |
| 14 | Psiquiatria | 2 | 4.0% | 34 |
| 15 | Estomaterapia | 1 | 2.0% | 12 |
| 16 | Medicina de Família e Comunidade | 1 | 2.0% | 6 |
| 17 | Neurocirurgia | 1 | 2.0% | 19 |
| 18 | Reumatologia Adulto | 1 | 2.0% | 23 |
| 19 | Reumatologia Pediátrica | 1 | 2.0% | 7 |
| | **Total** | **50** | **100%** | **1587** |
