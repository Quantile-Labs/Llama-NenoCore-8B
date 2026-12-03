"""Score Llama-NenoCore-8B (or any chat model) on FLORES-200 devtest with chrF++.

Reproduces the FLORES rows of the model card. The model is reached through
any OpenAI-compatible server: llama.cpp's `llama-server` for the GGUF, or
vLLM / SGLang for the BF16 weights.

    python eval/flores_chrf.py --flores flores200_dataset --direction en-sw
    python eval/flores_chrf.py --flores flores200_dataset --direction sw-en

FLORES-200: https://github.com/facebookresearch/flores/tree/main/flores200
(unpack `flores200_dataset.tar.gz`; the script reads `devtest/eng_Latn.devtest`
and `devtest/swh_Latn.devtest`).

Protocol, as on the card: one fixed instruction per direction in the
model's chat template, no system message, greedy decoding, at most 256 new
tokens, Unicode NFC, sacrebleu chrF++ (word order 2).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import unicodedata
import urllib.request
from pathlib import Path

INSTRUCTION = {
    "en-sw": "Translate the following English text into Swahili. Reply with the translation only.\n\n{}",
    "sw-en": "Translate the following Swahili text into English. Reply with the translation only.\n\n{}",
}
FILES = {"en-sw": ("eng_Latn", "swh_Latn"), "sw-en": ("swh_Latn", "eng_Latn")}


def read(flores: Path, code: str) -> list[str]:
    path = flores / "devtest" / f"{code}.devtest"
    return [unicodedata.normalize("NFC", line) for line in path.read_text(encoding="utf-8").splitlines()]


def translate(url: str, model: str, text: str, direction: str) -> str:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": INSTRUCTION[direction].format(text)}],
        "temperature": 0,
        "max_tokens": 256,
    }
    req = urllib.request.Request(f"{url.rstrip('/')}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        reply = json.load(r)["choices"][0]["message"]["content"] or ""
    return unicodedata.normalize("NFC", reply.strip())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--flores", type=Path, required=True, help="unpacked flores200_dataset folder")
    ap.add_argument("--direction", choices=sorted(INSTRUCTION), default="en-sw")
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible base URL")
    ap.add_argument("--model", default="Llama-NenoCore-8B", help="model name sent to the server")
    ap.add_argument("--limit", type=int, default=0, help="first N sentences only (0 = all 1,012)")
    ap.add_argument("--workers", type=int, default=1, help="parallel requests (match the server's slots)")
    ap.add_argument("--out", type=Path, help="write outputs and score as JSON")
    a = ap.parse_args(argv)

    from sacrebleu.metrics import CHRF

    src_code, ref_code = FILES[a.direction]
    src, ref = read(a.flores, src_code), read(a.flores, ref_code)
    if a.limit:
        src, ref = src[: a.limit], ref[: a.limit]

    with cf.ThreadPoolExecutor(a.workers) as pool:
        hyp = list(pool.map(lambda s: translate(a.url, a.model, s, a.direction), src))

    metric = CHRF(word_order=2)
    score = metric.corpus_score(hyp, [ref])
    print(f"FLORES-200 devtest {a.direction}: chrF++ {score.score:.2f} ({len(hyp)} sentences)")
    print(f"signature: {metric.get_signature()}")
    if a.out:
        rows = [{"i": i, "source": s, "output": h, "reference": r} for i, (s, h, r) in enumerate(zip(src, hyp, ref))]
        a.out.write_text(json.dumps({"direction": a.direction, "chrf++": score.score, "rows": rows},
                                    ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
