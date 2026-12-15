"""Check that an OpenAI-compatible server returns text from its completions and chat endpoints.

Usage: uv run scripts/check_server.py [http://localhost:8000]
"""

import json
import sys
from typing import Any
from urllib.request import Request, urlopen


def call(url: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    data = None if body is None else json.dumps(body).encode()
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def main() -> None:
    server = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://localhost:8000"
    model = call(f"{server}/v1/models")["data"][0]["id"]
    settings = {"model": model, "max_tokens": 32, "temperature": 0}
    question = "What is the capital of France?"

    completion = call(
        f"{server}/v1/completions", {**settings, "prompt": "The capital of France is"}
    )
    chat = call(
        f"{server}/v1/chat/completions",
        {
            **settings,
            "messages": [{"role": "user", "content": question}],
            # Qwen3 thinks first by default, which would use up max_tokens before any answer.
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )

    texts = {
        "completions": completion["choices"][0]["text"],
        "chat completions": chat["choices"][0]["message"]["content"],
    }
    print(f"model: {model}")
    for endpoint, text in texts.items():
        print(f"{endpoint}: {text!r}")
        if not (text and text.strip()):
            sys.exit(f"{endpoint} returned no text")


if __name__ == "__main__":
    main()
