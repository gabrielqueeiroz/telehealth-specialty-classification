# TDD e Testes Automatizados

## Objetivo
Estabelecer um ciclo TDD simples para evoluir o pipeline com seguranca:

1. Escrever teste que representa a regra esperada.
2. Rodar testes e observar falha (red).
3. Implementar/corrigir codigo (green).
4. Refatorar mantendo os testes passando.

## Escopo inicial de testes
- Regras de threshold e fallback em `teleconsultations/inference.py`.
- Regras de split temporal/aleatorio em:
  - `teleconsultations/run_shadow_mode_experiment.py`
  - `teleconsultations/run_modular_scenarios.py`

## Local dos testes
- `tests/test_inference.py`
- `tests/test_split_indices.py`

## Como executar
Pelo `unittest` nativo (sem dependencia extra):

```bash
python -m unittest discover -s tests -p "test_*.py"
```

## Quando adicionar novos testes
- Sempre que criar regra nova de decisao.
- Sempre que alterar logica de split/validacao.
- Sempre que corrigir bug em produção/shadow mode.

## Checklist rapido antes de commitar
- Testes locais passando.
- Cobertura de casos de erro esperados (ValueError/RuntimeError).
- Documentacao de experimento atualizada quando houver novo artefato ou parametro.
