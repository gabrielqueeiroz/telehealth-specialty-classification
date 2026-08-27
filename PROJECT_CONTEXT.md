# Project context

This repository holds the **retained** master's experiment on medical-specialty classification from teleconsultation text.

## Objective

Compare, on a shared stratified holdout (`split_20260529_193236`, 14 classes, 350 train / 1,315 test):

1. TF-IDF + Random Forest on `primary_text` only (no CIAP feature block).
2. QLoRA-adapted SLMs (Gemma-2-2B-IT, Qwen2.5-3B-Instruct, Phi-3.5-mini-instruct).
3. Qwen2.5-7B-Instruct as **base GGUF** inference via llama.cpp (not QLoRA).

The dataset is private healthcare data and is not distributed.

