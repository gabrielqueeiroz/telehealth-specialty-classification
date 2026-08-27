# Project context

This repository holds the **retained** master's experiment on medical-specialty classification from teleconsultation text.

## Objective

Compare, on a shared stratified holdout (`split_20260529_193236`, 14 classes, 350 train / 1,315 test):

1. TF-IDF + Random Forest (sparse text features, argmax).
2. Base instruction-model evaluation.
3. QLoRA-adapted SLMs (Gemma-2-2B-IT, Qwen2.5-3B-Instruct, Phi-3.5-mini-instruct).
4. Qwen2.5-7B-Instruct as **base GGUF** inference via llama.cpp (not QLoRA).

## Out of current scope

This snapshot does not present confidence-threshold fallback routing, dense SLM embeddings, SHAP/XAI, or older qualification pipelines (modular Ax / shadow) as part of the current experiment.

The dataset is private healthcare data and is not distributed.
