# Curadoria de Modelos SLM para Benchmark e LoRA

## Perguntas que guiam a curadoria
- Quais modelos recentes entregam melhor trade-off qualidade/custo para classificacao textual?
- Quais possuem boa capacidade em portugues e textos clinicos ruidosos?
- Quais sao viaveis para fine-tuning LoRA no ambiente atual?

## Processo de curadoria
1. Levantar candidatos recentes (familias e versoes).
2. Filtrar por licenca, disponibilidade e maturidade de ecossistema.
3. Filtrar por viabilidade de inferencia/treino local.
4. Benchmark inicial sem LoRA.
5. Selecionar top-2 para LoRA.
6. Medir ganho real `sem LoRA` vs `com LoRA`.

## Criterios de inclusao
- versao recente com rastreabilidade (tag/revision);
- evidencias publicas de desempenho em NLP geral;
- suporte pratico para LoRA (transformers/peft);
- custo computacional compativel com seu ambiente.

## Criterios de exclusao
- licenca restritiva para seu caso;
- modelo sem revision clara no hub;
- consumo inviavel para treino/inferencia no prazo do estudo.

## Como decidir se comparamos LoRA em todos
Recomendacao: **nao** comparar LoRA em todos na primeira rodada.

Regra:
- rodada 1: todos sem LoRA;
- rodada 2: top-2 com LoRA;
- rodada 3 (opcional): expandir LoRA para top-3 somente se diferencas forem pequenas.

## Resposta objetiva para seu desenho experimental
Sua ideia de comparar `modelo sem LoRA` vs `modelo com LoRA` para medir ganho real esta correta e deve ser obrigatoria para os finalistas.

Tambem faz sentido usar o modelo com LoRA como classificador principal, desde que passe os criterios de promocao definidos no protocolo.
