# Pipeline SADC - Contexto do Projeto

## Objetivo
Classificar solicitações clínicas em CIAP-2 e sugerir especialidade(s) com grau de confiança e justificativa textual para apoiar a regulação em telessaúde.

## Entrada
- Texto clínico livre da solicitação.
- Metadados estruturados quando disponíveis (ex.: data de solicitação, unidade, tipo de teleconsulta).

## Saída esperada
- CIAP-2 sugerido (quando houver evidência suficiente).
- Especialidade(s) sugerida(s).
- Confiança numérica e rótulo de confiança.
- Justificativa textual baseada no caso.
- Sinalização de revisão humana quando necessário.

## Regras importantes
- Nunca inventar dados ausentes.
- Em caso ambíguo ou inespecífico, sinalizar baixa confiança.
- Se confiança abaixo do limiar, usar fallback operacional (`Sem sugestao` e/ou revisão humana).
- Justificativas devem usar somente sinais presentes no texto de entrada.

## Decisões atuais
- CIAP-2 como codificação primária nesta fase.
- CID-10 é opcional e não é saída principal do pipeline atual.
- Execução em shadow mode antes de qualquer interferência no fluxo real.
- Comparação de cenários modulares (texto, ontologia, contexto e fallback) para validar robustez.

## Critérios mínimos de validação
- Caso claro para cardiologia.
- Caso claro para dermatologia.
- Caso ambíguo com múltiplas especialidades plausíveis.
- Caso com informação clínica insuficiente.
- Caso com múltiplas queixas.
- Caso com possível urgência para priorização de revisão humana.

## Fora de escopo (fase atual)
- Gerar diagnóstico médico fechado.
- Substituir decisão do regulador.
- Alterar o fluxo real antes de validação em shadow mode.
- Usar CID-10 como saída principal.

## Padrões de implementação
- Separar preprocessing, features, classificação e explicabilidade em módulos.
- Toda regra de decisão nova deve ter teste automatizado.
- Toda sugestão clínica deve retornar confiança e rastreabilidade.
- Justificativas devem evitar inferências não observadas nos dados de entrada.