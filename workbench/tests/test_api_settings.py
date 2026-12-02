import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from fastapi.testclient import TestClient

import edit_adapter
import server
from agent_settings import Settings
from prompt_contract import PREFIX_EN, english_instruction
from test_release import fixture


class SettingsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for context in (patch.dict(os.environ, {}, clear=True),
                        patch.object(server, "RUNTIME", self.root)):
            context.start()
            self.addCleanup(context.stop)
        context = patch.object(server, "AGENT_SETTINGS", Settings())
        context.start()
        self.addCleanup(context.stop)
        self.client = TestClient(server.app, base_url="http://127.0.0.1")

    def test_settings_validation_and_browser_trust_boundary(self):
        self.assertFalse(self.client.get("/api/health").json()["agent_available"])
        self.assertEqual(self.client.get("/api/agent/settings").json()["model"], "gpt-6-astra")
        with patch.object(server.EXECUTOR, "submit") as submit:
            response = self.client.post("/api/projects/" + "a" * 32 + "/agent", json={
                "instruction": "Move the object.", "state": {},
            })
            self.assertEqual(response.status_code, 503)
            submit.assert_not_called()
        value = {"key": "mock-memory-secret", "base_url": "http://127.0.0.1:9999/v1", "model": "mock-model"}
        for headers in ({"Origin": "https://evil.example"}, {"Origin": "null"},
                        {"Host": "evil.example"}, {"Sec-Fetch-Site": "cross-site"}):
            self.assertEqual(self.client.post("/api/agent/settings", json=value, headers=headers).status_code, 403)
            self.assertEqual(self.client.delete("/api/agent/settings", headers=headers).status_code, 403)
        self.assertEqual(self.client.post("/api/agent/settings", data=value).status_code, 415)
        for base in ("file:///tmp/x", "https://user:pass@host/v1",
                     "https://host/v1?key=secret", "https://host/v1#secret", "http://host:bad",
                     "http://host\\@other/v1"):
            self.assertEqual(self.client.post("/api/agent/settings", json={**value, "base_url": base}).status_code, 422)
        for data in ({"key": ["mock-memory-secret"]}, {"unknown": value}, value | {"key": "bad\nsecret"}):
            response = self.client.post("/api/agent/settings", json=data)
            self.assertEqual(response.status_code, 422)
            self.assertNotIn("mock-memory-secret", response.text)
        response = self.client.post("/api/agent/settings", json=value)
        self.assertEqual(response.status_code, 200)
        self.assertNotIn(value["key"], response.text)
        frozen = server.AGENT_SETTINGS.snapshot()
        self.assertNotIn(value["key"], repr(frozen))
        response = self.client.post("/api/agent/settings", json={
            "base_url": "http://localhost:9998/v1", "model": "changed"})
        self.assertTrue(response.json()["configured"])
        self.assertEqual(server.AGENT_SETTINGS.snapshot().key, value["key"])
        self.assertEqual(frozen.model, "mock-model")
        self.assertNotIn(value["key"], self.client.get("/api/health").text)
        self.assertNotIn(value["key"], self.client.get("/api/agent/settings").text)
        self.assertFalse(self.client.delete("/api/agent/settings").json()["configured"])
        self.assertEqual(frozen.key, value["key"])
        self.assertFalse(Settings().snapshot().public()["configured"])
        self.assertEqual(list(self.root.iterdir()), [])
        with patch.dict(os.environ, {"OPENAI_LOG": "debug"}):
            self.assertNotIn("OPENAI_LOG", frozen.environment())

    def test_environment_needs_explicit_base_and_clear_is_process_local(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "mock-env"}):
            self.assertFalse(Settings().snapshot().public()["configured"])
            with patch.dict(os.environ, {"OPENAI_BASE_URL": "http://localhost:9000/v1",
                                        "RULER_AGENT_MODEL": "env-model"}):
                settings = Settings()
                self.assertTrue(settings.snapshot().public()["configured"])
                settings.update(clear=True)
                self.assertFalse(settings.snapshot().public()["configured"])
                self.assertTrue(Settings().snapshot().public()["configured"])

    def test_instruction_and_final_worker_payload(self):
        secret = "mock-export-credential"
        server.AGENT_SETTINGS.update(key=secret, base_url="http://localhost:9999/v1")
        project = fixture(self.root)["id"]
        path = server.project_path(project)
        state = {"prompt": "Move the object."}
        server.atomic_json(path / "state.json", {"data": state, "revision": 1})
        self.assertEqual(server.get_project(project)["state"]["prompt"], "Move the object.")
        self.assertEqual(english_instruction({"prompt": "A new instruction."}), "A new instruction.")
        changed = server.patch_state(project, server.Patch(changes=[
            {"path": ["prompt"], "value": "Keep this exact instruction."}]))
        self.assertEqual(changed["data"], {"prompt": "Keep this exact instruction."})
        state = {**changed["data"], "kind": "move", "ratio": 1, "alpha": 0,
                 "points": {name: {"pixel": xy} for name, xy in zip(
                     ("R0", "R1", "A", "B", "P", "M"),
                     ([10, 44], [26, 44], [30, 32], [46, 32], [46, 32], [39, 36]))}}
        folder = self.root / ("a" * 32)
        metadata = server.build_conditions(path, state, folder)
        expected = PREFIX_EN + state["prompt"]
        self.assertEqual(metadata["prompt_model_en"], expected)
        calls = []

        def transport(base, token, endpoint, payload=None, **kwargs):
            calls.append((endpoint, payload))
            if endpoint == "/jobs":
                return {"id": folder.name, "status": "failed", "error": "Mock stopped after payload capture"}
            return {}

        with patch.object(edit_adapter, "transport", side_effect=transport):
            with self.assertRaises(RuntimeError):
                edit_adapter.run(folder / "request.json", folder / "output.png",
                                 base_url="http://mock", token="mock-worker")
        self.assertEqual(calls[0][1]["prompt"], expected)
        server.write_condition_bundle(folder)
        import zipfile
        with zipfile.ZipFile(folder / "conditions.zip") as bundle:
            exported = json.loads(bundle.read("request.json"))
            for name in bundle.namelist():
                self.assertNotIn(secret.encode(), bundle.read(name))
        self.assertEqual(exported["prompt_model_en"], expected)

    def test_real_agent_subprocess_uses_frozen_provider_configuration(self):
        received = []

        class Provider(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append((self.path, self.headers.get("Authorization"), body))
                response = json.dumps({
                    "id": "mock-completion", "object": "chat.completion", "created": 1,
                    "model": body["model"], "choices": [{
                        "index": 0, "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "What is the reference length?"},
                    }],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)

        provider = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
        thread = threading.Thread(target=provider.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(provider.server_close)
        self.addCleanup(provider.shutdown)
        base = f"http://127.0.0.1:{provider.server_port}/v1"
        secret = "mock-only-frozen-key"
        server.AGENT_SETTINGS.update(key=secret, base_url=base, model="mock-frozen-model")
        project = fixture(self.root)["id"]
        with patch.object(server.EXECUTOR, "submit") as submit:
            response = self.client.post(f"/api/projects/{project}/agent", json={
                "instruction": "Move the object.", "state": {}, "locale": "zh",
            })
        self.assertEqual(response.status_code, 200, response.text)
        worker, job, task, frozen = submit.call_args.args
        self.assertEqual(frozen.model, "mock-frozen-model")
        server.AGENT_SETTINGS.update(key="mock-new-key", base_url="http://127.0.0.1:1/v1", model="new-model")
        worker(job, task, frozen)
        self.assertEqual(job["status"], "needs_input")
        self.assertEqual(server.public_job(job)["agent_question"], "What is the reference length?")
        self.assertEqual(server.public_job(job)["agent_options"], [])
        self.assertEqual(len(received), 1)
        self.assertEqual(received[0][0], "/v1/chat/completions")
        self.assertEqual(received[0][1], "Bearer " + secret)
        self.assertEqual(received[0][2]["model"], "mock-frozen-model")
        for file in self.root.rglob("*"):
            if file.is_file():
                self.assertNotIn(secret.encode(), file.read_bytes(), file.name)
