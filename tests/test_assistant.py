import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from formation_rag.assistant import Assistant
from formation_rag.config import Settings
from formation_rag.generation import REFUSAL


@pytest.fixture
def llm_server():
    """Local HTTP server imitating an OpenAI-compatible API. It records the requests."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            server.requests.append(json.loads(body))
            message = {"role": "assistant", "content": server.reply}
            payload = json.dumps(
                {
                    "id": "1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "fake",
                    "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.requests, server.reply = [], "Elle coûte 1 790 € HT [1]."
    server.url = f"http://127.0.0.1:{server.server_port}/v1"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_answer_without_llm_quotes_the_catalogue():
    answer = Assistant(Settings()).ask("Combien coûte la formation Docker ?")
    assert "1 790 € HT" in answer.text
    assert answer.sources[0].course_id == "OPS-210"


def test_llm_receives_the_context_and_the_rules(llm_server):
    assistant = Assistant(Settings(llm_base_url=llm_server.url))
    answer = assistant.ask("Combien coûte la formation Docker ?")
    system, user = llm_server.requests[0]["messages"]
    assert answer.text == "Elle coûte 1 790 € HT [1]."
    assert len(answer.sources) == 4
    assert REFUSAL in system["content"]
    assert "[1] Docker et Kubernetes" in user["content"]
    assert "1 790 € HT" in user["content"]


def test_out_of_scope_question_never_reaches_the_llm(llm_server):
    answer = Assistant(Settings(llm_base_url=llm_server.url)).ask("Une recette de crêpes ?")
    assert answer.text == REFUSAL
    assert answer.sources == []
    assert llm_server.requests == []


def test_llm_refusal_shows_no_source(llm_server):
    llm_server.reply = REFUSAL
    answer = Assistant(Settings(llm_base_url=llm_server.url)).ask(
        "Le formateur Docker est-il sympa ?"
    )
    assert answer.text == REFUSAL
    assert answer.sources == []


def test_unreachable_llm_falls_back_to_the_catalogue():
    assistant = Assistant(Settings(llm_base_url="http://127.0.0.1:9/v1"))
    answer = assistant.ask("Combien coûte la formation Docker ?")
    assert "1 790 € HT" in answer.text
    assert "indisponible" in answer.warning


def test_api_key_is_never_printed():
    assert "secret-value" not in repr(Settings(llm_api_key="secret-value"))
