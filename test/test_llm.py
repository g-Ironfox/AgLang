import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import subprocess
import sys
from threading import Thread
from typing import Any
import unittest
from unittest.mock import Mock, patch

import requests

from aglang import AgError, run
from examples.llm.aglang_llm import create_llm_module


class LLMTests(unittest.TestCase):
    source = (Path(__file__).resolve().parents[1] / "examples" / "llm" / "llm.ag").read_text(encoding="utf-8")

    def response(self, payload=None, *, raw=None, status=200):
        response = Mock(status_code=status)
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.iter_content.return_value = [raw if raw is not None else json.dumps(payload).encode()]
        return response

    def execute(self, **kwargs):
        return run(self.source, modules={"llm": create_llm_module("test-key", **kwargs)})

    @patch("examples.llm.aglang_llm.requests.post")
    def test_output_buffer_checks_utf8_capacity(self, post):
        post.return_value = self.response({"choices": [{"message": {"content": "你好"}}]})
        self.assertEqual(self.execute(), 6)
        post.return_value = self.response({"choices": [{"message": {"content": "x" * 8192}}]})
        with self.assertRaisesRegex(AgError, "buffer too small"):
            self.execute()

    @patch("examples.llm.aglang_llm.requests.post")
    def test_request_contract_and_text_result(self, post):
        post.return_value = self.response({"choices": [{"message": {"content": "hello"}}]})
        self.assertEqual(self.execute(base_url="https://example.invalid/v1/", timeout=12), 5)
        args, kwargs = post.call_args
        self.assertEqual(args, ("https://example.invalid/v1/chat/completions",))
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(kwargs["json"], {
            "model": "deepseek-flash", "max_tokens": 256, "stream": False,
            "messages": [{"role": "system", "content": "Answer briefly."},
                         {"role": "user", "content": "What is an interpreter?"}],
        })
        self.assertEqual(kwargs["timeout"], 12)
        self.assertFalse(kwargs["allow_redirects"])
        self.assertTrue(kwargs["stream"])

    @patch("examples.llm.aglang_llm.requests.post")
    def test_http_network_and_response_errors(self, post):
        cases = [
            (self.response(status=401), None, "HTTP error 401"),
            (self.response(status=302), None, "HTTP error 302"),
            (None, requests.Timeout("private"), "timed out"),
            (None, requests.ConnectionError("private"), "network request failed"),
            (self.response(raw=b"not json"), None, "invalid JSON"),
            (self.response([]), None, "invalid completion"),
            (self.response({"choices": []}), None, "no completion choice"),
            (self.response({"choices": [{"message": {"content": None}}]}), None, "no text content"),
        ]
        for response, error, pattern in cases:
            post.return_value, post.side_effect = response, error
            with self.subTest(pattern=pattern), self.assertRaisesRegex(AgError, pattern) as caught:
                self.execute()
            self.assertNotIn("test-key", str(caught.exception))
            self.assertNotIn("private", str(caught.exception))

    @patch("examples.llm.aglang_llm.requests.post")
    def test_response_size_and_empty_text(self, post):
        post.return_value = self.response(raw=b"x" * 20)
        with self.assertRaisesRegex(AgError, "response size limit"):
            self.execute(max_response_bytes=10)
        post.return_value = self.response({"choices": [{"message": {"content": ""}}]})
        self.assertEqual(self.execute(), 0)

    @patch("examples.llm.aglang_llm.requests.post")
    def test_invalid_inputs_fail_before_network(self, post):
        for old, new in [('.max_tokens = 256', '.max_tokens = 0'),
                         ('.model = "deepseek-flash"', '.model = ""'),
                         ('.role = "user"', '.role = "invalid"')]:
            with self.subTest(new=new), self.assertRaises(AgError):
                run(self.source.replace(old, new), modules={"llm": create_llm_module("test-key")})
        post.assert_not_called()

    def test_invalid_host_configuration(self):
        for kwargs in [{"api_key": ""}, {"base_url": "file:///tmp"},
                       {"timeout": 0}, {"timeout": float("nan")}, {"max_response_bytes": -1}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                create_llm_module(**({"api_key": "test-key"} | kwargs))

    def test_cli_registers_module_and_calls_http_api(self):
        received = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append((self.path, self.headers.get("Authorization"),
                                 json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                payload = json.dumps({"choices": [{"message": {"content": "hello"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                result = subprocess.run(
                    [sys.executable, "-m", "examples.llm.aglang_llm", "examples/llm/llm.ag", "--base-url",
                     f"http://127.0.0.1:{server.server_port}"],
                    cwd=Path(__file__).resolve().parents[1], env={**os.environ, "DEEPSEEK_API_KEY": "test-key",
                                                  "NO_PROXY": "127.0.0.1"},
                    capture_output=True, text=True, timeout=15,
                )
            finally:
                server.shutdown()
                thread.join(timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "5")
        self.assertEqual(len(received), 1)
        self.assertEqual(received[0][:2], ("/chat/completions", "Bearer test-key"))
        self.assertEqual(received[0][2]["model"], "deepseek-flash")

    def test_cli_requires_explicit_credentials(self):
        env = dict(os.environ)
        env.pop("DEEPSEEK_API_KEY", None)
        result = subprocess.run(
            [sys.executable, "-m", "examples.llm.aglang_llm", "examples/llm/llm.ag"],
            cwd=Path(__file__).resolve().parents[1], env=env, capture_output=True, text=True, timeout=15,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("set DEEPSEEK_API_KEY", result.stderr)
        self.assertNotIn("unknown host module", result.stderr)


if __name__ == '__main__':
    unittest.main()
