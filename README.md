# Fine-tuning Transformers: from DeBERTa to QLoRA on a 7B LLM

Three end-to-end fine-tuning projects with the Hugging Face stack, going from a classic encoder to a quantized 7B-parameter LLM on a single free-tier GPU.

| # | Notebook | Task | Model | Technique | Result |
|---|---|---|---|---|---|
| 01 | [NLI on GLUE MNLI](notebooks/01_nli_deberta_mnli.ipynb) | Sentence-pair classification (entailment / neutral / contradiction) | DeBERTa-v3-large | Full fine-tuning | **0.91** acc. in-domain, **0.87** on unseen genres |
| 02 | [Extractive QA on SQuAD](notebooks/02_extractive_qa_deberta_squad.ipynb) | Answer-span prediction | DeBERTa-v3-large | Full fine-tuning, offset-based span alignment | 20/20 held-out questions (spot check) |
| 03 | [Generative QA with QLoRA](notebooks/03_generative_qa_qwen25_qlora.ipynb) | Copy the answer from the passage | Qwen2.5-7B (base) | 4-bit NF4 + LoRA, answer-only loss, constrained beam search | 97.5% on 20 questions, **80.2%** on 32 extra passages |

## Highlights

- **Joint sentence-pair encoding** and model selection by macro-F1, with an out-of-domain split (*mismatched*) kept for the final test.
- **Character-offset alignment** to map annotated answers to tokens even when a word appears several times in the passage.
- **QLoRA on a 16 GB T4**: 4-bit double-quantized base model, LoRA adapters, gradient checkpointing, loss masked to the answer tokens.
- **Constrained decoding**: a prefix trie built from the passage forces beam search to produce spans that literally exist in the context, so the LLM cannot hallucinate answers.
- Held-out *articles* (not just questions) for model selection, to avoid leakage between dev and test.

## Honest caveats

- Datasets were filtered to short passages/premises so each run fits in one Colab session; numbers are not comparable with full-dataset leaderboards.
- QA results come from small evaluation samples (20 + 32 questions) using a word-overlap metric. Notebook 03 shows how much a 20-question check can overstate performance (97.5% vs 80.2%).
- In notebook 02, the dev metric logged during training is buggy (see the note in the notebook); the final evaluation is independent of it.

## Run it

Each notebook runs top to bottom on Google Colab with a GPU runtime (T4 or better):

```bash
pip install -r requirements.txt
```

Model revisions, seeds and library versions are pinned. Notebook 03 downloads ~15 GB of weights and trains for ~2 h on a T4.

## Stack

PyTorch · 🤗 Transformers · Datasets · Accelerate · PEFT · bitsandbytes · scikit-learn

## Context

Originally developed during the Master's in Big Data, Data Science & AI (Universidad Complutense de Madrid) and restructured as a standalone project. Model choice, training setup and decoding strategy are my own. Notebook narrative is in English; some code identifiers and printed messages are in Spanish.

## Author

**Alejandro Rodríguez Cervera** · [GitHub](https://github.com/AlejandroRodriguezCervera)
