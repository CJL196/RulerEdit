import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletion

import server
from agent_settings import Settings
from point_agent.agent import restored_messages, run
from point_agent.harness import Harness
from test_release import fixture


QUESTION = "What is the known physical length of the reference segment?\nPlease include the unit."


def completion(name=None, arguments=None, text=None):
    message = {"role": "assistant", "content": text}
    if name:
        message["tool_calls"] = [{"id": "call_" + name, "type": "function",
                                  "function": {"name": name, "arguments": json.dumps(arguments)}}]
    return {"id": "mock", "object": "chat.completion", "created": 1, "model": "gpt-6-astra",
            "choices": [{"index": 0, "finish_reason": "tool_calls" if name else "stop",
                         "message": message}]}


def planning_response(messages):
    calls = [call["function"]["name"] for message in messages for call in message.get("tool_calls", [])]
    if not any(message["role"] == "assistant" and message.get("content") == QUESTION for message in messages):
        # A plain-text reply without tool calls is how the agent asks the user.
        return completion(text=QUESTION)
    if "set_reference" not in calls:
        return completion("set_reference", {"id": "ref", "R0": [10, 44], "R1": [26, 44]})
    if "measure_points" not in calls:
        return completion("measure_points", {"points": [{"id": "target", "pixel": [46, 32]}]})
    if "preview_edit" not in calls:
        return completion("preview_edit", {
            "id": "edit", "object_id": "object", "description": "Move the target",
            "kind": "move", "mode": "ruler", "reference_id": "ref",
            "A": [30, 32], "B": [46, 32], "P": [46, 32], "M": [39, 36],
            "length_ratio": "1", "anchor_fraction": 0,
            "edit_prompt": "Move the target right; preserve the other objects.",
            "edit_prompt_en": "Move the target right; preserve the other objects.",
        })
    results = [json.loads(message["content"]) for message in messages if message["role"] == "tool"]
    return completion("submit_plan", {"reviewed_revision": results[-1]["revision"], "summary": "Target ready."})


class FakeClient:
    def __init__(self, responder):
        self.requests = []
        self.responder = responder
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return ChatCompletion.model_validate(self.responder(kwargs["messages"]))


class FollowupTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for context in (patch.object(server, "RUNTIME", self.root),
                        patch.object(server, "JOBS", {}),
                        patch.object(server, "AGENT_SETTINGS", Settings())):
            context.start()
            self.addCleanup(context.stop)
        server.AGENT_SETTINGS.update(key="mock-followup-secret", base_url="http://127.0.0.1:1/v1")
        self.project = fixture(self.root)["id"]
        self.client = TestClient(server.app, base_url="http://127.0.0.1")

    def harness(self, output=None):
        path = server.project_path(self.project)
        task = self.root / "task.json"
        task.write_text(json.dumps({
            "schema": "point_agent_task_v1", "task_id": "test",
            "image": str(path / "source.png"), "prediction": str(path / "prediction.npz"),
            "interaction_profile": server.WORKBENCH_PROFILE,
            "instruction": "Move the target by the reference length.",
        }))
        return Harness(task, output or self.root / "agent")

    def test_text_reply_pauses_and_archives_question(self):
        harness = self.harness()
        client = FakeClient(planning_response)
        self.assertEqual(run(harness, client=client), "needs_input")
        self.assertEqual(len(client.requests), 1)
        archived = json.loads((harness.output / "conversation.json").read_text())
        self.assertEqual(archived[-1], {"role": "assistant", "content": QUESTION})
        self.assertEqual(harness.state["question"], {"question": QUESTION, "options": []})
        names = [tool["function"]["name"] for tool in client.requests[0]["tools"]]
        self.assertNotIn("request_user_input", names)

    def test_localized_intent_tasks_keep_stable_sketch_markers(self):
        for locale in ("en", "zh"):
            with self.subTest(locale=locale), patch.object(server.EXECUTOR, "submit") as submit:
                job = server.agent_start(self.project, server.AgentRequest(
                    instruction="Move the object.", locale=locale,
                    state={"intent_segments": {"S1": {"kind": "move", "label": "Object",
                                                     "pixels": [[30, 32], [46, 32]]}}}))
                task = submit.call_args.args[2]
                self.assertEqual(task["sketches"][0]["role"], "target_ruler_intent")
                self.assertEqual(task["sketches"][0]["id"], "S1")
                task_file = self.root / f"intent-{locale}.json"
                server.atomic_json(task_file, task)
                harness = Harness(task_file, self.root / f"intent-{locale}")
                self.assertTrue((harness.output / harness.render()).is_file())
                self.assertFalse((harness.output / "index.html").exists())
                server.cancel_job(job["id"])

    def test_question_resume_preserves_tools_images_and_workspace(self):
        harness = self.harness()
        harness.call("write_file", {"path": "notes.py", "content": "print('measurement notes')"})
        harness.call("measure_points", {"points": [{"id": "prior", "pixel": [20, 20]}]})
        first = FakeClient(planning_response)
        self.assertEqual(run(harness, client=first), "needs_input")
        before = harness.state["points"].copy()
        resumed = Harness.resume(harness.output)
        self.assertIn("measurement notes", resumed.call("read_file", {"path": "notes.py"})["result"]["stdout"])
        second = FakeClient(planning_response)
        self.assertEqual(run(resumed, client=second, reply="The reference is 10 cm."), "submitted")
        self.assertEqual(resumed.state["points"]["prior"], before["prior"])
        messages = second.requests[0]["messages"]
        replies = [index for index, message in enumerate(messages) if message.get("content") == "The reference is 10 cm."]
        self.assertEqual(len(replies), 1)
        self.assertEqual(messages[replies[0] - 1], {"role": "assistant", "content": QUESTION})
        self.assertNotIn("image_sha256", json.dumps(messages))
        self.assertIn("data:image/png;base64,", json.dumps(messages))

    def test_choice_question_reaches_job_and_resumes_with_option(self):
        job = server.new_job(self.project, "agent")
        server.meta_update(server.project_path(self.project), latest_agent_job_id=job["id"])
        harness = self.harness(self.root / "jobs" / job["id"] / "agent")
        asking = FakeClient(lambda messages: completion("ask_user", {
            "question": "Which edge is the reference?", "options": ["Front edge", "Back edge"]}))
        self.assertEqual(run(harness, client=asking), "needs_input")
        server.job_update(job, status="needs_input",
                          agent_question=harness.state["question"]["question"],
                          agent_options=harness.state["question"]["options"])
        public = server.public_job(job)
        self.assertEqual(public["agent_question"], "Which edge is the reference?")
        self.assertEqual(public["agent_options"], ["Front edge", "Back edge"])
        resumed = Harness.resume(harness.output)
        client = FakeClient(lambda messages: completion(text="Thanks."))
        run(resumed, client=client, reply="Front edge")
        sent = client.requests[0]["messages"]
        tool_reply = next(index for index, message in enumerate(sent) if message["role"] == "tool")
        self.assertEqual(sent[tool_reply + 1], {"role": "user", "content": "Front edge"})
        self.assertEqual(resumed.state["question"], {"question": "Thanks.", "options": []})

    def waiting_job(self):
        job = server.new_job(self.project, "agent")
        server.meta_update(server.project_path(self.project), latest_agent_job_id=job["id"])
        harness = self.harness(self.root / "jobs" / job["id"] / "agent")
        run(harness, client=FakeClient(planning_response))
        server.job_update(job, status="needs_input", agent_instruction="Original task",
                          agent_question=QUESTION, agent_active_seconds=0)
        return job

    def test_resume_guards_cancel_and_budget(self):
        job = self.waiting_job()
        endpoint = f"/api/projects/{self.project}/agent/{job['id']}/resume"
        body = {"reply": "10 cm", "question_id": server.public_job(job)["question_id"]}
        self.assertEqual(self.client.post(endpoint, json=body | {"question_id": "stale"}).status_code, 409)
        other = fixture(self.root)["id"]
        self.assertEqual(self.client.post(endpoint.replace(self.project, other), json=body).status_code, 409)
        with patch.object(server.EXECUTOR, "submit") as submit:
            self.assertEqual(self.client.post(endpoint, json=body).status_code, 200)
            self.assertEqual(self.client.post(endpoint, json=body).status_code, 409)
            submit.assert_called_once()
        server.cancel_job(job["id"])
        self.assertEqual(self.client.post(endpoint, json=body).status_code, 409)
        server.job_update(job, status="needs_input", agent_active_seconds=server.AGENT_BUDGET)
        body["question_id"] = server.public_job(job)["question_id"]
        self.assertEqual(self.client.post(endpoint, json=body).status_code, 409)
        self.assertEqual(job["status"], "budget_exhausted")
        server.job_update(job, status="needs_input", agent_active_seconds=0)
        server.cancel_job(job["id"])
        self.assertEqual(job["status"], "cancelled")
        for file in (self.root / "jobs").rglob("*"):
            if file.is_file():
                self.assertNotIn(b"mock-followup-secret", file.read_bytes())

    def test_cumulative_turn_budget(self):
        harness = self.harness()
        client = FakeClient(lambda messages: completion(text="Let me think."))
        self.assertEqual(run(harness, client=client), "needs_input")
        self.assertEqual(len(client.requests), 1)
        harness.state["status"] = "running"
        self.assertEqual(run(harness, client=client, max_turns=1, reply="Continue"), "budget_exhausted")
        self.assertEqual(len(client.requests), 1)

    def test_concurrent_resume_and_waiting_time(self):
        job = self.waiting_job()
        server.job_update(job, agent_active_seconds=7)
        output = self.root / "jobs" / job["id"] / "agent"
        rows = [json.loads(line) for line in (output / "trajectory.jsonl").read_text().splitlines()]
        for row in rows:
            row["time_unix"] -= 86400
        (output / "trajectory.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        body = server.AgentResumeRequest(reply="10 cm", question_id=server.public_job(job)["question_id"])

        def attempt():
            try:
                server.agent_resume(self.project, job["id"], body)
                return 200
            except server.HTTPException as error:
                return error.status_code

        with patch.object(server.EXECUTOR, "submit") as submit, ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(attempt) for _ in range(2)]
            self.assertEqual(sorted(future.result() for future in futures), [200, 409])
            submit.assert_called_once()
        self.assertEqual(job["agent_active_seconds"], 7)
        self.assertEqual(job["resume_count"], 1)

    def test_missing_archived_image_is_rejected_before_resume(self):
        job = self.waiting_job()
        endpoint = f"/api/projects/{self.project}/agent/{job['id']}/resume"
        body = {"reply": "10 cm", "question_id": server.public_job(job)["question_id"]}
        output = self.root / "jobs" / job["id"] / "agent"
        for image in [output / "source.png", *(output / "frames").glob("*.png")]:
            image.unlink()
        with patch.object(server.EXECUTOR, "submit") as submit:
            self.assertEqual(self.client.post(endpoint, json=body).status_code, 409)
            submit.assert_not_called()
        self.assertEqual(job["status"], "needs_input")

    def test_running_subprocess_cancel_and_cumulative_time_budget(self):
        entered = threading.Event()
        release = threading.Event()

        class Provider(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                entered.set()
                release.wait(10)
                data = json.dumps(completion(text="Mock delayed response")).encode()
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        provider = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
        threading.Thread(target=provider.serve_forever, daemon=True).start()
        self.addCleanup(provider.server_close)
        self.addCleanup(provider.shutdown)
        self.addCleanup(release.set)
        server.AGENT_SETTINGS.update(key="mock-followup-secret",
                                     base_url=f"http://127.0.0.1:{provider.server_port}/v1")
        with patch.object(server.EXECUTOR, "submit") as submit:
            server.agent_start(self.project, server.AgentRequest(instruction="Move target", state={}))
        worker, job, task, config = submit.call_args.args
        thread = threading.Thread(target=worker, args=(job, task, config))
        thread.start()
        self.assertTrue(entered.wait(10))
        server.cancel_job(job["id"])
        thread.join(10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(job["status"], "cancelled")
        self.assertNotIn(job["id"], server.PROCESSES)
        release.set()
        with patch.object(server.EXECUTOR, "submit") as submit:
            server.agent_start(self.project, server.AgentRequest(instruction="Move target", state={}))
        worker, job, task, config = submit.call_args.args
        server.job_update(job, agent_active_seconds=server.AGENT_BUDGET - 0.01)
        worker(job, task, config)
        self.assertEqual(job["status"], "budget_exhausted")
        self.assertGreaterEqual(job["agent_active_seconds"], server.AGENT_BUDGET)
        self.assertNotIn(job["id"], server.PROCESSES)

    def test_synthetic_snapshot_restores_without_provider(self):
        job = server.new_job(self.project, "agent")
        server.meta_update(server.project_path(self.project), latest_agent_job_id=job["id"])
        output = self.root / "jobs" / job["id"] / "agent"
        harness = self.harness(output)
        self.assertTrue(harness.call("measure_points", {
            "points": [{"id": "midpoint", "pixel": [40, 32]}]})["ok"])
        self.assertTrue(harness.call("set_reference", {
            "id": "ref", "R0": [10, 44], "R1": [26, 44]})["ok"])
        question = "Does halfway mean the midpoint in the 3D scene?"
        self.assertEqual(run(harness, client=FakeClient(
            lambda messages: completion(text=question))), "needs_input")
        before = json.loads((output / "state.json").read_text())
        restored = restored_messages(output)
        self.assertNotIn("image_sha256", json.dumps(restored))
        server.job_update(job, status="needs_input", agent_question=question,
                          agent_active_seconds=0, agent_options=[])
        server.JOBS.pop(job["id"])
        public = self.client.get(f"/api/jobs/{job['id']}").json()
        self.assertIn("halfway", public["agent_question"].lower())
        with patch.object(server.EXECUTOR, "submit") as submit:
            response = self.client.post(f"/api/projects/{self.project}/agent/{job['id']}/resume", json={
                "reply": "Use the midpoint in the 3D scene.", "question_id": public["question_id"]})
            self.assertEqual(response.status_code, 200, response.text)
            submit.assert_called_once()
        resumed = Harness.resume(output)
        client = FakeClient(lambda messages: completion(text="Mock-only question"))
        self.assertEqual(run(resumed, client=client, reply="Use the midpoint in the 3D scene."), "needs_input")
        sent = client.requests[0]["messages"]
        reply = next(index for index, message in enumerate(sent)
                     if message == {"role": "user", "content": "Use the midpoint in the 3D scene."})
        self.assertEqual(sent[reply - 1]["role"], "assistant")
        self.assertIn("halfway", sent[reply - 1]["content"].lower())
        self.assertEqual(resumed.state["points"], before["points"])
        self.assertEqual(resumed.state["references"], before["references"])
        self.assertEqual(resumed.state["revision"], before["revision"])


if __name__ == "__main__":
    unittest.main()
