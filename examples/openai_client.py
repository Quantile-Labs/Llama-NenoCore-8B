"""Chat with Llama-NenoCore-8B through any OpenAI-compatible server.

Start a server first, for example with llama.cpp:

    llama-server -m Llama-NenoCore-8B.Q4_K_M.gguf -c 4096 --port 8080

then:

    pip install openai
    python examples/openai_client.py
"""

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")

reply = client.chat.completions.create(
    model="Llama-NenoCore-8B",
    messages=[{"role": "user", "content": "Eleza kwa ufupi faida za kunywa maji ya kutosha kila siku."}],
    max_tokens=256,
)
print(reply.choices[0].message.content)
