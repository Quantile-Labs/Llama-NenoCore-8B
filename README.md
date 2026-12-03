<p align="center"><a href="https://quantilelabs.com/"><img src="assets/nenocore-header.gif" alt="NenoCore: Llama 3.1, made faster and lighter for Swahili. The same Swahili sentence takes 60 tokens with the Llama 3.1 tokenizer and 38 with NenoCore." width="100%"></a></p>

# Llama-NenoCore-8B

![The same Swahili passage streamed by the adapted-from model and by Llama-NenoCore-8B](assets/demo.gif)

<sub>The same FLORES-200 passage in Swahili: a replay of real tokenisations,
streamed at the decode speed measured in llama.cpp on an Apple M4 (12
tokens per second for both models) and shown at 2× speed. The text colour
changes at each token boundary.</sub>

Llama-NenoCore-8B is an 8B Swahili and English assistant from
[Quantile Labs](https://quantilelabs.com/), built with Llama 3.1. It adds
5,000 Swahili tokens to the Llama 3.1 vocabulary. As a result, Swahili
takes about 37% fewer tokens and is written **75% faster** on a laptop,
and translation is more accurate than in the model it was adapted from.

- **Weights:** [quantile-labs/Llama-NenoCore-8B](https://huggingface.co/quantile-labs/Llama-NenoCore-8B)
  on Hugging Face, as BF16 safetensors and a 4.9 GB Q4_K_M GGUF.
- **Model card:** on the Hugging Face page. It covers the full
  evaluation, intended use, limitations and licence.

This repository holds usage examples and the script that reproduces the
model card's FLORES scores.

## Results

![Llama-NenoCore-8B against the adapted-from model: speed-up, token reduction and quality](assets/results.gif)

The baseline is the model Llama-NenoCore-8B was adapted from: Lugha-Llama-8B-wura,
with Llama 3.1 8B Instruct's chat behaviour.

| | Adapted-from model | Llama-NenoCore-8B |
|---|---|---|
| Swahili tokens per word (FLORES devtest) | 2.46 | 1.56 |
| Writing speed, Swahili, Apple M4, Q4_K_M | 4.8 words/s | 8.4 words/s (75% faster) |
| English → Swahili chrF++, FLORES devtest | 51.65 | 53.87 |
| Swahili → English chrF++, FLORES devtest | 59.16 | 61.02 |
| AfriMGSM Swahili accuracy | 47.6 | 55.2 |

The model card gives intervals, seeds and comparisons with other open
models.

## Quick start

**llama.cpp** (runs offline in about 6 GB of memory):

```sh
hf download quantile-labs/Llama-NenoCore-8B Llama-NenoCore-8B.Q4_K_M.gguf --local-dir .
llama-server -m Llama-NenoCore-8B.Q4_K_M.gguf -c 4096 --port 8080
python examples/openai_client.py
```

**Transformers:**

```sh
pip install "transformers>=4.45" torch accelerate
python examples/chat_transformers.py
```

Llama-NenoCore-8B uses its own tokenizer, which is Llama 3.1's plus 5,000
Swahili tokens. Load the tokenizer from the Llama-NenoCore-8B repository, not
from Llama 3.1. Standard chat templates and OpenAI-compatible servers
work without changes.

## Reproducing the FLORES scores

```sh
pip install -r requirements.txt
llama-server -m Llama-NenoCore-8B.Q4_K_M.gguf -c 8192 -np 4 --port 8080
python eval/flores_chrf.py --flores flores200_dataset --direction en-sw --workers 4
python eval/flores_chrf.py --flores flores200_dataset --direction sw-en --workers 4
```

`flores200_dataset` is the unpacked
[FLORES-200](https://github.com/facebookresearch/flores/tree/main/flores200)
release. The protocol is the model card's: one fixed instruction per
direction, greedy decoding, at most 256 new tokens, and sacrebleu chrF++
(word order 2). For the BF16 weights, point `--url` at a vLLM or SGLang
server. Expect small differences between runtimes and between the GGUF
and BF16 files.

## Licence

- **Code in this repository:** Apache-2.0 (`LICENSE`).
- **Model weights:** the
  [Llama 3.1 Community License](https://www.llama.com/llama3_1/license/)
  and the
  [Acceptable Use Policy](https://www.llama.com/llama3_1/use-policy/).
  See `NOTICE` and the model card.

## Citation

See `CITATION.cff`. Llama-NenoCore-8B is adapted from Lugha-Llama
(arXiv:2504.06536) and Meta's Llama 3.1.
