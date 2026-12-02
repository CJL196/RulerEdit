import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import server
from agent_history import chat_history
import test_agent_followup as followup
from test_agent_followup import completion


class HistoryTest(unittest.TestCase):
    def test_repeated_replies_recover_in_order_without_observation_or_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "agent").mkdir()
            events = [
                {"id": 0, "kind": "request", "turn": 1},
                {"id": 1, "kind": "message", "text": "Which edge?"},
                {"id": 2, "kind": "message", "text": "Front edge"},
                {"id": 3, "kind": "request", "turn": 2},
                {"id": 4, "kind": "tool_call", "name": "measure_points"},
                {"id": 5, "kind": "message", "text": "Front edge"},
                {"id": 6, "kind": "request", "turn": 3},
            ]
            initial = [
                {"role": "system", "content": "PRIVATE SYSTEM"},
                {"role": "user", "content": [{"type": "text", "text": "PRIVATE TASK"},
                                            {"type": "image_sha256", "sha256": "private"}]},
            ]
            answer = {"role": "user", "content": "Front edge"}
            observation = {"role": "user", "content": [{"type": "text", "text": "PRIVATE OVERLAY"}]}
            rows = [
                {"event": "agent_config", "payload": {"api_key": "mock-private-key"}},
                {"event": "request", "payload": {"turn": 1, "messages": initial}},
                {"event": "response", "payload": {"turn": 1, "response": completion(text="Which edge?")}},
                {"event": "request", "payload": {"turn": 2, "messages": initial + [answer]}},
                {"event": "response", "payload": {"turn": 2, "response": completion(
                    "measure_points", {}, text="I will measure the front edge.")}},
                {"event": "request", "payload": {"turn": 3, "messages": initial + [answer, observation, answer]}},
            ]
            (root / "agent/trajectory.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + '\n{"incomplete":')
            replies, messages = chat_history({"events": events}, root)
            self.assertEqual(replies, [{"text": "Front edge", "event_id": 2},
                                       {"text": "Front edge", "event_id": 5}])
            self.assertEqual(messages, [{"text": "Which edge?", "event_id": 1, "turn": 1},
                                        {"text": "I will measure the front edge.", "before_event_id": 4, "turn": 2}])
            public = json.dumps([replies, messages])
            self.assertNotIn("PRIVATE", public)
            self.assertNotIn("mock-private-key", public)

    def test_pending_persisted_reply_without_event(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            replies, _ = chat_history({"agent_replies": [{"text": "10 cm"}], "events": [
                {"kind": "request", "id": 0, "turn": 1}]}, root)
            self.assertEqual(replies, [{"text": "10 cm", "before_event_id": 1}])

    def test_assistant_text_precedes_tools_including_long_and_multipart_text(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(server, "RUNTIME", Path(temporary)):
            job = server.new_job("test-project", "agent")
            for turn, text in enumerate(["Plan " + "x" * 12500,
                                          [{"type": "text", "text": "Check the second measurement."}]], 1):
                server.relay_agent_event(job, {"event": "response", "payload": {
                    "turn": turn, "response": completion("calculate", {"expression": "1"}, text=text)}})
            self.assertEqual([row["kind"] for row in job["events"]],
                             ["message", "tool_call", "message", "tool_call"])
            self.assertEqual(len(job["events"][0]["text"]), 12505)
            self.assertEqual(job["events"][0]["role"], "assistant")
            self.assertEqual(job["events"][2]["text"], "Check the second measurement.")
            server.relay_agent_event(job, {"event": "response", "payload": {"response": {"choices": []}}})


class ReplyPersistenceTest(unittest.TestCase):
    def test_resume_roundtrip_get_and_sse_restore_user_role(self):
        # Reuse the existing isolated API/harness fixture without inheriting its tests.
        fixture = followup.FollowupTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        job = fixture.waiting_job()
        body = {"reply": "Front edge", "question_id": server.public_job(job)["question_id"]}
        with patch.object(server.EXECUTOR, "submit"):
            response = fixture.client.post(
                f"/api/projects/{fixture.project}/agent/{job['id']}/resume", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["agent_replies"], [{"text": "Front edge", "event_id": 0}])
        server.job_update(job, status="cancelled")
        server.JOBS.pop(job["id"])
        restored = fixture.client.get(f"/api/jobs/{job['id']}").json()
        self.assertEqual(restored["agent_instruction"], "Original task")
        self.assertEqual(restored["agent_replies"], response.json()["agent_replies"])
        stream = fixture.client.get(f"/api/jobs/{job['id']}/events").text
        self.assertIn('"role": "user"', stream)
        self.assertIn('"agent_replies"', stream)
        self.assertNotIn("mock-followup-secret", stream)


if __name__ == "__main__":
    unittest.main()
