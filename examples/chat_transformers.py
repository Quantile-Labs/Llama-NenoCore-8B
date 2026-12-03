"""Run Llama-NenoCore-8B (BF16) with Hugging Face Transformers.

Needs a GPU with about 18 GB of memory, or Apple silicon with 24 GB or more.

    pip install transformers accelerate
    python examples/chat_transformers.py
"""

from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "quantile-labs/Llama-NenoCore-8B"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype="bfloat16", device_map="auto")

messages = [{"role": "user", "content": "Translate into Swahili: The farmers will sell their maize at the market tomorrow."}]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
