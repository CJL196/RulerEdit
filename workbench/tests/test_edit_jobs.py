import asyncio
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import server
from agent_settings import Settings
from edit_public import public_edit
from test_release import fixture


class EditJobsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for context in (
            patch.object(server, "RUNTIME", self.root),
            patch.object(server, "JOBS", {}),
            patch.object(server, "AGENT_SETTINGS", Settings()),
            patch.dict(os.environ, {"RULER_EDIT_TOKEN": "mock-only"}),
            patch("edit_adapter.service_health", return_value={"status": "ready"}),
        ):
            context.start()
            self.addCleanup(context.stop)
        server.AGENT_SETTINGS.update(key="mock-only", base_url="http://127.0.0.1:1/v1")
        self.project = fixture(self.root)["id"]
        self.client = TestClient(server.app, base_url="http://127.0.0.1")
        self.body = server.ConditionsRequest(
            state={"kind": "move", "ratio": 1, "alpha": 0, "prompt": "Move the object."},
            invoke_edit=True)

    def latest(self, project=None):
        response = self.client.get(f"/api/projects/{project or self.project}/jobs/latest")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_concurrent_submissions_share_one_persisted_job(self):
        with patch.object(server.EXECUTOR, "submit") as submit, ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(server.conditions, self.project, self.body) for _ in range(2)]
            jobs = [future.result() for future in futures]
            self.assertEqual(jobs[0]["id"], jobs[1]["id"])
            submit.assert_called_once()
        job_id = jobs[0]["id"]
        server.JOBS.clear()
        self.assertEqual(self.latest()["id"], job_id)
        self.assertEqual(server.get_project(self.project)["latest_edit_job_id"], job_id)
        self.assertEqual(self.client.get(f"/api/jobs/{job_id}").json()["status"], "queued")
        # Reattach even after the form or service configuration has changed.
        with patch.dict(os.environ, {"RULER_EDIT_TOKEN": ""}), patch.object(server.EXECUTOR, "submit") as submit:
            body = server.ConditionsRequest(state={"unknown": "invalid"}, invoke_edit=True)
            self.assertEqual(server.conditions(self.project, body)["id"], job_id)
            submit.assert_not_called()

    def test_terminal_jobs_allow_new_edits_without_losing_latest_result(self):
        with patch.object(server.EXECUTOR, "submit"):
            for status in ("completed", "failed", "cancelled"):
                job = server.conditions(self.project, self.body)
                saved = server.get_job(job["id"])
                server.job_update(saved, status=status, result_url="/mock/output.png" if status == "completed" else None)
                self.assertEqual(self.latest()["status"], status)
                if status == "completed":
                    self.assertEqual(self.latest()["result_url"], "/mock/output.png")
                following = server.conditions(self.project, self.body)
                self.assertNotEqual(following["id"], job["id"])
                server.cancel_job(following["id"])

    def test_latest_pointer_is_project_scoped_and_ignores_condition_previews(self):
        self.assertIsNone(self.latest())
        first = server.new_job(self.project, "edit")
        server.job_update(first, status="completed", created_at=1)
        latest = server.new_job(self.project, "edit")
        server.job_update(latest, status="failed", created_at=2)
        server.new_job(self.project, "conditions")
        other = fixture(self.root)["id"]
        foreign = server.new_job(other, "edit")
        server.meta_update(server.project_path(self.project), latest_edit_job_id=foreign["id"])
        server.JOBS.clear()
        self.assertIsNone(self.latest())
        self.assertIsNone(self.latest(other))
        server.meta_update(server.project_path(self.project), latest_edit_job_id=latest["id"])
        self.assertEqual(self.latest()["id"], latest["id"])
        server.meta_update(server.project_path(self.project), latest_edit_job_id="f" * 32)
        self.assertIsNone(self.latest())
        self.assertEqual(self.client.get(
            f"/api/projects/{self.project}/jobs/latest?kind=unknown").status_code, 422)
        self.assertEqual(self.client.get(
            f"/api/projects/{self.project}/jobs/latest?kind=agent").status_code, 422)

    def test_public_health_job_sse_and_cancel_filter_private_metadata(self):
        private = {
            "checkpoint_step": 6000, "model": "RulerEdit",
            "message": "Loading BF16 diffusion model and LoRA",
            "edit_progress": {"message": "Sampling 12/40 \u00b7 RulerEdit", "step": 12, "steps": 40},
            "inference": {"checkpoint_step": 6000, "lora_sha256": "a" * 64, "gpu_uuid": "private-device"},
        }
        job = server.new_job(self.project, "edit")
        server.job_update(job, **private, status="completed")
        server.event(job, "status", text=private["message"], checkpoint_step=6000)
        server.meta_update(server.project_path(self.project), latest_edit_job_id=job["id"])
        for endpoint in (
            "/api/jobs/" + job["id"], "/api/jobs/" + job["id"] + "/events",
            f"/api/projects/{self.project}/jobs/latest",
        ):
            response = self.client.get(endpoint)
            self.assertEqual(response.status_code, 200)
            self.assertNotIn("6000", response.text)
            self.assertNotIn("checkpoint", response.text)
            self.assertNotIn("private-device", response.text)
        response = self.client.post(f"/api/jobs/{job['id']}/cancel")
        self.assertNotIn("6000", response.text)
        self.assertEqual(job["inference"]["checkpoint_step"], 6000)
        self.assertEqual(public_edit(private)["edit_progress"]["step"], 12)
        self.assertEqual(public_edit(private)["inference"]["lora_sha256"], "a" * 64)
        with patch.dict(os.environ, {"RULER_EDIT_TOKEN": "mock-only"}), \
                patch("edit_adapter.service_health", return_value=private | {"status": "ready"}):
            self.assertNotIn("6000", self.client.get("/api/health").text)
            with patch("edit_adapter.service_health", side_effect=RuntimeError()):
                response = self.client.get("/api/health")
                self.assertEqual(response.json()["edit_service"]["status"], "unavailable")
                self.assertNotIn("checkpoint", response.text)

    def test_public_projection_preserves_model_text_and_private_receipt(self):
        raw = {"message": "Sampling 12/40 \u00b7 RulerEdit",
               "inference": {"lora": "release", "lora_sha256": "a" * 64, "gpu_uuid": "private"},
               "profile": "internal",
               "prompt_model_en": "Keep the user's instruction unchanged."}
        original = json.loads(json.dumps(raw))
        result = public_edit(raw)
        self.assertEqual(result["message"], raw["message"])
        self.assertEqual(result["inference"]["lora"], "RulerEdit")
        self.assertNotIn("profile", result)
        self.assertNotIn("gpu_uuid", result["inference"])
        self.assertEqual(result["prompt_model_en"], raw["prompt_model_en"])
        self.assertEqual(raw, original)

    def test_sse_snapshots_replay_current_progress_and_result_after_disconnect(self):
        job = server.new_job(self.project, "edit")
        server.job_update(job, status="running", message="Sampling 1/40")
        server.event(job, "status", text="Starting")

        class Request:
            headers = {"Last-Event-ID": "0"}

            async def is_disconnected(self):
                return False

        async def check():
            stream = await server.job_events(job["id"], Request())
            iterator = stream.body_iterator
            first = await anext(iterator)
            self.assertIn("event: snapshot", first)
            self.assertIn("Sampling 1/40", first)
            self.assertNotIn("Starting", first)
            server.job_update(job, message="Sampling 9/40")
            await anext(iterator)  # heartbeat
            self.assertIn("Sampling 9/40", await anext(iterator))
            await iterator.aclose()
            self.assertEqual(job["status"], "running")
            server.job_update(job, status="completed", result_url="/output.png")
            stream = await server.job_events(job["id"], Request())
            messages = "".join([item async for item in stream.body_iterator])
            self.assertIn("event: closed", messages)
            self.assertIn("/output.png", messages)

        asyncio.run(check())

    def test_agent_running_and_waiting_jobs_are_reattached(self):
        job = server.new_job(self.project, "agent")
        server.meta_update(server.project_path(self.project), latest_agent_job_id=job["id"])
        body = server.AgentRequest(instruction="New request", state={})
        with patch.object(server.EXECUTOR, "submit") as submit:
            for status in ("queued", "running", "needs_input"):
                server.job_update(job, status=status, agent_question="Which edge?")
                self.assertEqual(server.agent_start(self.project, body)["id"], job["id"])
            submit.assert_not_called()
            server.cancel_job(job["id"])
            self.assertNotEqual(server.agent_start(self.project, body)["id"], job["id"])
            submit.assert_called_once()

    def test_cancelled_condition_worker_never_starts_or_completes(self):
        job = server.new_job(self.project, "edit")
        server.cancel_job(job["id"])
        with patch.object(server, "build_conditions") as build:
            server.condition_worker(job, {}, True)
            build.assert_not_called()
        self.assertEqual(job["status"], "cancelled")
        job = server.new_job(self.project, "conditions")

        def cancel_while_building(*args):
            server.cancel_job(job["id"])
            return {"input_images": ["source", "move"]}

        with patch.object(server, "build_conditions", side_effect=cancel_while_building):
            server.condition_worker(job, {}, False)
        self.assertEqual(job["status"], "cancelled")

    def test_condition_worker_runs_injected_adapter_and_exports_public_result(self):
        job = server.new_job(self.project, "edit")
        directory = self.root / "jobs" / job["id"]
        state = {"kind": "move", "ratio": 1, "alpha": 0, "prompt": "Move the object.",
                 "points": {name: {"pixel": xy} for name, xy in zip(
                     ("R0", "R1", "A", "B", "P", "M"),
                     ([10, 44], [26, 44], [30, 32], [46, 32], [46, 32], [39, 36]))}}
        script = (
            "import json; from pathlib import Path; from PIL import Image; "
            "request=json.loads(Path('request.json').read_text()); "
            "Image.new('RGB', tuple(request['source_coordinate_size'])).save('output.png'); "
            "Path('inference.json').write_text(json.dumps({'lora':'RulerEdit',"
            "'lora_sha256':'mock-digest','physical_gpu':0,'wall_seconds':1,"
            "'gpu_uuid':'private-device','profile':'internal'}))"
        )
        with patch.object(server, "adapter_command", return_value=[server.PYTHON, "-c", script]) as command:
            server.condition_worker(job, state, True)
        command.assert_called_once_with(directory)
        self.assertEqual(job["status"], "completed", job)
        self.assertTrue((directory / "output.png").is_file())
        self.assertTrue((directory / "conditions.zip").is_file())
        self.assertEqual(job["inference"]["gpu_uuid"], "private-device")
        self.assertNotIn("gpu_uuid", server.public_job(job)["inference"])
        self.assertNotIn(job["id"], server.PROCESSES)


if __name__ == "__main__":
    unittest.main()
