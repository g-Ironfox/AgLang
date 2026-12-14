"""Opt-in OpenAI-compatible Chat Completions host module for AgLang."""
from __future__ import annotations

import json
import math
import os
import sys
from urllib.parse import urlsplit

import requests

from aglang import AgError, HostFunction, HostModule, Type, run


def create_chat_client(api_key: str, *, base_url: str = "https://api.deepseek.com",
                      timeout: float = 60, max_response_bytes: int = 1_000_000):
    """Bind credentials and network policy without exposing them to AgLang."""
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("api_key must be a nonempty string")
    parsed = urlsplit(base_url)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("base_url must be an HTTP(S) URL without credentials, query or fragment")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive finite number")
    if type(max_response_bytes) is not int or max_response_bytes <= 0:
        raise ValueError("max_response_bytes must be a positive integer")
    endpoint = base_url.rstrip("/") + "/chat/completions"

    def llm_chat(config: dict, messages: list[dict]) -> str:
        model = config["model"]
        max_tokens = config["max_tokens"]
        if not isinstance(model, str) or not model.strip():
            raise AgError("llm_chat requires a nonempty model")
        if type(max_tokens) is not int or max_tokens <= 0:
            raise AgError("llm_chat requires positive max_tokens")
        if not messages:
            raise AgError("llm_chat requires at least one message")
        payload_messages = []
        for message in messages:
            role, content = message["role"], message["content"]
            if role not in ("system", "user", "assistant") or not isinstance(content, str):
                raise AgError("llm_chat messages require a system, user or assistant role and string content")
            payload_messages.append({"role": role, "content": content})
        try:
            with requests.post(
                endpoint,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": model, "messages": payload_messages, "max_tokens": max_tokens, "stream": False},
                timeout=timeout, allow_redirects=False, stream=True,
            ) as response:
                if not 200 <= response.status_code < 300:
                    raise AgError(f"llm_chat HTTP error {response.status_code}")
                data = bytearray()
                for chunk in response.iter_content(chunk_size=8192):
                    if len(data) + len(chunk) > max_response_bytes:
                        raise AgError("llm_chat response size limit exceeded")
                    data.extend(chunk)
        except requests.Timeout:
            raise AgError("llm_chat request timed out") from None
        except requests.RequestException:
            raise AgError("llm_chat network request failed") from None
        try:
            result = json.loads(data)
        except (ValueError, UnicodeError):
            raise AgError("llm_chat received invalid JSON") from None
        if not isinstance(result, dict):
            raise AgError("llm_chat received an invalid completion")
        choices = result.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise AgError("llm_chat received no completion choice")
        message = choices[0].get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise AgError("llm_chat received no text content")
        return message["content"]

    return llm_chat


def create_llm_module(api_key: str, **options) -> HostModule:
    chat = create_chat_client(api_key, **options)

    text = Type("Pointer", Type("char", const=True))
    output = Type("Pointer", Type("char"))

    def llm_chat(config, messages, count, answer):
        if config is None or messages is None or not 0 < count <= len(messages):
            raise AgError("llm_chat requires config and a valid message count")
        if answer is None: raise AgError("llm_chat needs an output buffer")
        settings = config.read()
        settings["model"] = settings["model"].read_cstr()
        payload = [{k: v.read_cstr() for k, v in messages[i].items()} for i in range(count)]
        answer.write_cstr(chat(settings, payload))

    return HostModule(
        structs={
            "LLMConfig": {"model": text, "max_tokens": Type("int")},
            "LLMMessage": {"role": text, "content": text},
        },
        functions={"llm_chat": HostFunction(
            (Type("Pointer", Type("LLMConfig", const=True)),
             Type("Pointer", Type("LLMMessage", const=True)), Type("int"), output),
            Type("void"), llm_chat,
        )},
    )


def main() -> int:
    """Run an AgLang file with the explicitly registered LLM capability."""
    import argparse

    parser = argparse.ArgumentParser(description="Run an AgLang file with the LLM module")
    parser.add_argument("file", help="AgLang source file (.ag)")
    parser.add_argument("--base-url", default="https://api.deepseek.com",
                        help="OpenAI-compatible API base URL")
    args = parser.parse_args()
    if not args.file.endswith(".ag"):
        parser.error("source files must use the .ag extension")
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        parser.error("set DEEPSEEK_API_KEY to enable the LLM module")
    try:
        with open(args.file, "r", encoding="utf-8") as source_file:
            result = run(source_file.read(), modules={
                "llm": create_llm_module(api_key, base_url=args.base_url),
            })
        print(json.dumps(result, ensure_ascii=True))
        return 0
    except (AgError, OSError, UnicodeError, ValueError) as exc:
        print(f"AgLang error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
