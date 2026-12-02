import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
import zipfile
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import edit_worker
import server
from point_agent.agent import SYSTEM, tools_for
from point_agent.geometry import digest
from point_agent.harness import Harness
from point_agent.harness import WORKSPACE_TOOLS
from point_agent.workspace import MAX_OUTPUT, RUNTIME as WORKSPACE_RUNTIME, Workspace
from prompt_contract import PREFIX_EN
from point_agent.rendering import render_annotations
import sweep
import transport


def fixture(root):
    rgb = np.zeros((64, 96, 3), dtype=np.uint8)
    rgb[..., 0] = np.arange(96, dtype=np.uint8) * 2
    rgb[..., 1] = np.arange(64, dtype=np.uint8)[:, None] * 3
    image = Image.fromarray(rgb)
    source = root / "fixture.png"
    image.save(source)
    prediction = root / "prediction.npz"
    np.savez(prediction, depth=np.full((64, 96), 2.),
             intrinsics=[[80., 0., 48.], [0., 80., 32.], [0., 0., 1.]],
             rgb_sha256=digest(source), depth_input_size=[96, 64])
    with patch.object(server.EXECUTOR, "submit"):
        project = server.new_project("Synthetic fixture", image, image.size)
    path = server.project_path(project["id"])
    shutil.copyfile(prediction, path / "prediction.npz")
    server.materialize_depth(path)
    return server.read_json(path / "project.json")


class ReleaseTest(unittest.TestCase):
    def test_inference_model_construction_has_no_training_checkpointing(self):
        import qwen_editing
        transformer = SimpleNamespace(config=SimpleNamespace(zero_cond_t=True),
                                      requires_grad_=Mock(), add_adapter=Mock())
        loader = Mock(return_value=transformer)
        adapter = Mock(return_value="adapter-config")
        with patch.dict(sys.modules, {
                "diffusers": SimpleNamespace(QwenImageTransformer2DModel=SimpleNamespace(from_pretrained=loader)),
                "peft": SimpleNamespace(LoraConfig=adapter)}), \
                patch.object(qwen_editing, "FlowModel", return_value="flow") as flow:
            config = {"model": "mock-model", "lora_rank": 16, "lora_alpha": 16}
            self.assertEqual(qwen_editing.load_flow_model(config), "flow")
            transformer.requires_grad_.assert_called_once_with(False)
            transformer.add_adapter.assert_called_once_with("adapter-config")
            flow.assert_called_once_with(transformer)
            self.assertEqual(adapter.call_args.kwargs["r"], 16)
            self.assertEqual(adapter.call_args.kwargs["lora_alpha"], 16)
            self.assertEqual(adapter.call_args.kwargs["target_modules"], [
                "to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj", "to_out.0", "to_add_out"])

    def test_cli_resume_requires_a_reply_and_rejects_replay(self):
        with tempfile.TemporaryDirectory() as temporary:
            for flags in (["--resume"], ["--reply-file", "reply.txt"], ["--replay", "actions.json"]):
                with self.subTest(flags=flags):
                    result = subprocess.run(
                        [sys.executable, str(server.SCRIPTS / "run_point_agent.py"),
                         "--output", str(Path(temporary) / "run"), *flags],
                        capture_output=True, text=True, timeout=15)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertFalse((Path(temporary) / "run").exists())

    def test_shifted_scene_with_no_destination_is_black(self):
        source = np.full((4, 6, 3), 123, dtype=np.uint8)
        k = np.array([[6., 0, 3], [0, 6., 2], [0, 0, 1]])
        points, valid = sweep.depth_points(np.ones((4, 6)), k)
        for delta, mask in (([100., 0, 0], valid), ([0, 0, 0], np.zeros_like(valid)),
                            ([0, 0, -2.], valid)):
            with self.subTest(delta=delta, valid=int(mask.sum())):
                image, coverage = transport.forward_splat(source, points, mask, np.asarray(delta), k)
                np.testing.assert_array_equal(image, np.zeros_like(source))
                np.testing.assert_array_equal(coverage, np.zeros((4, 6), dtype=bool))

    def test_swept_segment_crossing_near_plane_remains_visible(self):
        k = np.array([[20., 0, 16], [0, 20., 16], [0, 0, 1]])
        endpoints = np.array([[[-.04, 0, .01], [.3, 0, 1.]]])
        for segment in (endpoints, endpoints[:, ::-1]):
            clipped, parameters, visible = sweep.clip_near(segment)
            self.assertTrue(visible.all())
            self.assertEqual(clipped[..., 2].min(), sweep.NEAR)
            uv = sweep.project(clipped, k)
            self.assertTrue(np.isfinite(uv).all())
            depth, opacity, hits = sweep.raster_rulers(uv, clipped[..., 2], parameters, 32, 32)
            self.assertGreater((hits > 0).sum(), 10)
            self.assertTrue(np.isfinite(depth[hits > 0]).all())
            self.assertEqual(opacity[16, 22], .95)
            self.assertEqual(opacity[16, 5], .5)
        self.assertTrue(np.isfinite(sweep.project(np.array([[0., 0, sweep.NEAR]]), k)).all())
        self.assertTrue(np.isnan(sweep.project(np.array([[0., 0, sweep.NEAR - 1e-6]]), k)).all())
        self.assertEqual(len(sweep.clip_near(np.array([[[0., 0, .01], [1., 0, .02]]]))[0]), 0)

    def test_swept_segments_preserve_length_and_midplane(self):
        points = np.random.default_rng(42).normal(size=(100, 3))
        q = np.array([1., 2., 3.]) / np.sqrt(14)
        ruler = {"midpoint": np.array([.2, -.3, 2]), "q": q, "length": 1.7, "d": .5}
        endpoints = sweep.ruler_segments(points, ruler)
        error = np.abs(np.linalg.norm(endpoints[:, 1] - endpoints[:, 0], axis=1) / ruler["length"] - 1)
        residual = np.abs((endpoints.mean(axis=1) - ruler["midpoint"]) @ q) / ruler["d"]
        self.assertLess(error.max(), 1e-10)
        self.assertLess(residual.max(), 1e-10)

    def test_intent_arrows_and_labels_are_locale_independent(self):
        source = Image.new("RGB", (256, 192), (80, 80, 80))
        images = []
        for label in ("Target ruler intent S1 / MOVE", "\u76ee\u6807\u5c3a\u610f\u56fe S1 / MOVE"):
            task = {"sketches": [{"label": label, "pixels": [[40, 100], [200, 100]],
                                  "role": "target_ruler_intent", "id": "S1"}]}
            image, _ = render_annotations(source, task, {})
            images.append(np.asarray(image))
            plain, _ = render_annotations(source, {"sketches": [
                {"label": label, "pixels": [[40, 100], [200, 100]]}]}, {})
            difference = np.any(np.asarray(image) != np.asarray(plain), axis=2)
            self.assertTrue(difference[72:98, 120:180].any())  # S1 label
            self.assertTrue(difference[92:108, 187:204].any())  # arrowhead
        np.testing.assert_array_equal(*images)

    def test_condition_download_filters_private_receipts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.object(server, "RUNTIME", root):
                project = server.project_path(fixture(root)["id"])
                state = {"kind": "move", "ratio": 1, "alpha": 0, "prompt": "Move the object.",
                         "points": {key: {"pixel": xy} for key, xy in zip(
                             ("R0", "R1", "A", "B", "P", "M"),
                             ([10, 44], [26, 44], [30, 32], [46, 32], [46, 32], [39, 36]))}}
                folder = root / "export"
                request = server.build_conditions(project, state, folder)
                private = {"profile": "internal", "checkpoint_step": 6000, "gpu_uuid": "private-device",
                           "new_private_field": "future", "physical_gpus": [4, 5]}
                server.atomic_json(folder / "request.json", request | private)
                receipt = private | {"lora_sha256": "a" * 64, "input_sha256": request["input_sha256"],
                                     "prompt_sha256": hashlib.sha256(request["prompt_model_en"].encode()).hexdigest(),
                                     "negative_prompt": " "}
                server.atomic_json(folder / "inference.json", receipt)
                before = {name: (folder / name).read_bytes() for name in ("request.json", "inference.json")}
                server.write_condition_bundle(folder)
                with zipfile.ZipFile(folder / "conditions.zip") as archive:
                    exported = json.loads(archive.read("request.json"))
                    inference = json.loads(archive.read("inference.json"))
                    for key in private:
                        self.assertNotIn(key, exported)
                        self.assertNotIn(key, inference)
                    self.assertNotIn("edit_profile", exported)
                    self.assertEqual(exported["prompt_model_en"], request["prompt_model_en"])
                    self.assertEqual(exported["ruler"], request["ruler"])
                    self.assertEqual(inference["negative_prompt"], " ")
                    self.assertEqual(inference["prompt_sha256"], receipt["prompt_sha256"])
                    self.assertEqual(inference["lora_sha256"], "a" * 64)
                    for name, signature in zip(exported["input_images"], exported["input_sha256"]):
                        self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), signature)
                for name, value in before.items():
                    self.assertEqual((folder / name).read_bytes(), value)

    def test_single_resize_and_dual_cue_plans_remain_editable(self):
        for dual in (False, True):
            with self.subTest(dual=dual), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                harness = self.harness_for(root)
                self.assertTrue(harness.call("set_reference", {
                    "id": "ref", "R0": [10, 44], "R1": [26, 44]})["ok"])
                args = {"id": "edit", "object_id": "object", "description": "Edit the object",
                        "kind": "move" if dual else "resize", "mode": "ruler", "reference_id": "ref",
                        "A": [30, 32], "B": [46, 32], "P": [46, 32] if dual else [30, 32],
                        "M": [39, 36], "length_ratio": "1", "anchor_fraction": 0,
                        "edit_prompt": "Edit the object.", "edit_prompt_en": "Edit the object."}
                if dual:
                    args.update(companion={"kind": "resize", "A": [30, 32], "B": [46, 32],
                                           "P": [30, 32], "length_ratio": "2", "anchor_fraction": 0},
                                coupling={"type": "final_extent", "source_start": [30, 32],
                                          "source_end": [46, 32], "transport_resize": False,
                                          "description": "Keep the start fixed; move the end right."})
                preview = harness.call("preview_edit", args)
                self.assertTrue(preview["ok"], preview)
                harness.delivered_revision = preview["revision"]
                self.assertTrue(harness.call("submit_plan", {
                    "reviewed_revision": preview["revision"], "summary": "Reviewed."})["ok"])
                plan = harness.editable_controls()["edit"]
                self.assertEqual(bool(plan.get("companion")), dual)
                state = {"kind": plan["kind"], "ratio": plan["target_length_ratio_d"],
                         "alpha": plan["anchor_fraction"], "prompt": plan["edit_prompt_en"],
                         "points": {key: {"pixel": xy} for key, xy in plan["pixels"].items()}}
                state["points"]["M"] = {"pixel": plan["M"]}
                if dual:
                    state.update(companion=plan["companion"], coupling=plan["coupling"])
                project = next((root / "runtime/projects").iterdir())
                metadata = server.build_conditions(project, state, root / "conditions")
                self.assertEqual(metadata["input_roles"], ["source", "move", "resize"] if dual else ["source", "resize"])

    def test_dual_gpu_guard_checks_both_assigned_devices(self):
        uuids = ("GPU-first", "GPU-second")
        with patch.object(edit_worker, "GPU_IDS", (4, 5)), patch.object(edit_worker, "GPU_UUIDS", uuids), \
                patch.dict(edit_worker.os.environ, {"CUDA_VISIBLE_DEVICES": ",".join(uuids)}), \
                patch.object(edit_worker.subprocess, "check_output",
                             side_effect=["GPU-first, 24570\n", "", "GPU-second, 24570\n", "123\n"]) as smi:
            with self.assertRaisesRegex(RuntimeError, "GPU 5 is no longer free"):
                edit_worker.check_gpu()
            self.assertEqual([entry.args[0][2] for entry in smi.call_args_list], ["4", "4", "5", "5"])

    def test_local_state_and_both_model_cues(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.object(server, "RUNTIME", root):
                project_id = fixture(root)["id"]
                self.assertEqual(server.annotation_doc(project_id)["revision"], 0)
                points = {name: {"pixel": xy} for name, xy in
                          zip(("R0", "R1", "A", "B", "P", "M"),
                              ([10, 44], [26, 44], [30, 32], [46, 32], [46, 32], [39, 36]))}
                doc = server.patch_state(project_id, server.Patch(changes=[
                    {"path": ["points"], "value": points},
                    {"path": ["ratio"], "value": 1},
                ]))
                self.assertEqual(doc["revision"], 1)
                self.assertEqual(server.annotation_doc(project_id), doc)
                for kind in ("move", "resize"):
                    folder = root / kind
                    request = server.build_conditions(
                        server.project_path(project_id),
                        {**doc["data"], "kind": kind, "alpha": 0, "prompt": "Edit the object."},
                        folder)
                    self.assertEqual(request["input_roles"], ["source", kind])
                    self.assertFalse(request["gt_used"])
                    self.assertEqual(json.loads((folder / "request.json").read_text()), request)
                    with Image.open(folder / "editor_reference.png") as cue:
                        self.assertEqual(cue.size, (768, 512))
                        self.assertGreater(np.asarray(cue).std(), 0)

    def test_locator_changes_only_the_marked_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.object(server, "RUNTIME", root):
                project = server.project_path(fixture(root)["id"])
                points = {key: {"pixel": xy} for key, xy in zip(
                    ("R0", "R1", "A", "B", "P"), ([10, 44], [26, 44], [30, 32], [46, 32], [46, 32]))}
                state = {"kind": "move", "ratio": 1, "alpha": 0,
                         "prompt": "Move the object.", "points": points}
                first = server.build_conditions(project, {
                    **state, "points": {**points, "M": {"pixel": [28, 36]}}}, root / "first")
                second = server.build_conditions(project, {
                    **state, "points": {**points, "M": {"pixel": [39, 36]}}}, root / "second")
                # M is recorded with the controls but never samples depth.
                without_m = lambda ruler: {**ruler, "controls": {k: v for k, v in ruler["controls"].items() if k != "M"}}
                self.assertEqual(without_m(first["ruler"]), without_m(second["ruler"]))
                self.assertEqual(set(first["ruler"]["controls"]) - {"M"}, set(points))
                self.assertEqual(set(first["editable_controls"]["pixels"]), set(points))
                self.assertNotEqual(first["input_sha256"][0], second["input_sha256"][0])
                self.assertEqual(first["input_sha256"][1:], second["input_sha256"][1:])
                with Image.open(root / "second/editor_source.png") as source:
                    self.assertEqual(source.size, (768, 512))
                    self.assertEqual(source.getpixel((316, 292)), (32, 128, 255))
                    self.assertNotEqual(source.getpixel((372, 260)), (32, 128, 255))

    def test_text_only_agent_selects_reference_and_previews_calculated_ratio(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.object(server, "RUNTIME", root):
                project = server.project_path(fixture(root)["id"])
                task = root / "task.json"
                task.write_text(json.dumps({
                    "schema": "point_agent_task_v1", "task_id": "text_only",
                    "image": str(project / "source.png"), "prediction": str(project / "prediction.npz"),
                    "instruction": "Move the object right by half the width of the reference block.",
                    "interaction_profile": server.WORKBENCH_PROFILE,
                }))
                harness = Harness(task, root / "agent")
                self.assertEqual(harness.state["references"], {})

                def call(name, **args):
                    response = harness.call(name, args)
                    self.assertTrue(response["ok"], response)
                    return response

                call("set_reference", id="ref", R0=[10, 44], R1=[26, 44])
                self.assertEqual(call("calculate", id="ratio", expression="(ref/2)/ref")["result"]["value"], .5)
                preview = call("preview_edit", id="edit", object_id="object", description="Shift the object",
                               kind="move", mode="ruler", reference_id="ref", A=[30, 32], B=[46, 32],
                               P=[46, 32], M=[39, 36], length_ratio="ratio", anchor_fraction=0,
                               edit_prompt="Move the object right.", edit_prompt_en="Move the object right.")
                args = {"reviewed_revision": preview["revision"], "summary": "Move right."}
                self.assertFalse(harness.call("submit_plan", args)["ok"])
                harness.delivered_revision = preview["revision"]
                call("submit_plan", **args)
                plan = harness.editable_controls()["edit"]
                self.assertFalse(plan["reference_locked"])
                self.assertEqual(plan["target_length_ratio_d"], .5)
                self.assertEqual(plan["pixels"]["P"], [46, 32])
                self.assertEqual(plan["M"], [39, 36])
                self.assertNotIn("M", plan["pixels"])
                server.validate_agent_plan(project, plan)

    def test_frozen_editor_prefix_bytes(self):
        # The training prefix is a model contract, independent of README wording.
        self.assertEqual(hashlib.sha256(PREFIX_EN.encode("utf-8")).hexdigest(),
                         "3c5745076663d8d25e4026c3203b0f1a0bf1ce3f9d166f68946bd30aad1854ac")
        self.assertEqual(server.PREFIX_EN, PREFIX_EN)

    def harness_for(self, root, **task):
        path = root / "task.json"
        path.write_text(json.dumps({"schema": "point_agent_task_v1", "task_id": "test",
                                   "instruction": "Test", "image": "fixture.png",
                                   "prediction": "prediction.npz",
                                   "interaction_profile": server.WORKBENCH_PROFILE, **task}))
        with patch.object(server, "RUNTIME", root / "runtime"):
            fixture(root)
        return Harness(path, root / "run")

    def test_agent_tools_keep_workspace_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            self.harness_for(Path(temp))
            schema = {entry["function"]["name"]: entry["function"]["parameters"]
                      for entry in tools_for()}
            self.assertTrue(WORKSPACE_TOOLS.issubset(schema))
            self.assertEqual(schema["run_bash"]["required"], ["command"])
            self.assertEqual(schema["run_python"]["properties"]["timeout_seconds"]["maximum"], 60)
            self.assertIn("run_bash(command, timeout_seconds?)", SYSTEM)
            self.assertIn("ask_user", schema)

    def test_workbench_contract_keeps_bilingual_instruction(self):
        with tempfile.TemporaryDirectory() as temp:
            harness = self.harness_for(Path(temp), interaction_profile=server.WORKBENCH_PROFILE)
            schema = {entry["function"]["name"]: entry["function"]["parameters"]
                      for entry in tools_for()}
            self.assertIn("edit_prompt_en", schema["preview_edit"]["required"])
            self.assertEqual(schema["ask_user"]["required"], ["question", "options"])
            self.assertTrue(harness.call("report_progress", {"text": "Measured the reference ruler."})["ok"])
            bad = harness.call("ask_user", {"question": "Which?", "options": ["A", "A"]})
            self.assertFalse(bad["ok"])
            self.assertEqual(harness.state["status"], "running")
            asked = harness.call("ask_user", {"question": "Which edge?", "options": ["Front edge", "Back edge"]})
            self.assertTrue(asked["ok"])
            self.assertEqual(harness.state["status"], "needs_input")
            self.assertEqual(harness.state["question"]["options"], ["Front edge", "Back edge"])

    def test_workspace_rejects_escapes_and_isolates_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "a").mkdir(); (Path(temp) / "b").mkdir()
            first, second = Workspace(Path(temp) / "a"), Workspace(Path(temp) / "b")
            (first.work / "test.py").write_text("print(42)")
            self.assertEqual(second.inventory(), {})
            for name in ("write_file", "read_file", "run_python"):
                for path in ("/etc/passwd", "../other.py", "nested/../test.py"):
                    with self.subTest(name=name, path=path), self.assertRaisesRegex(ValueError, "relative"):
                        first.call(name, {"path": path, "content": "not written"}, 1)

    @unittest.skipUnless(shutil.which("bwrap") and shutil.which("prlimit")
                         and (WORKSPACE_RUNTIME / "bin/python").exists(),
                         "Linux sandbox or sandbox runtime missing; run scripts/setup_sandbox.sh")
    def test_sandbox_environment_bash_output_and_timeout(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            for name in ("source.png", "input_prediction.npz"):
                (run / name).write_bytes(b"input")
            workspace = Workspace(run)
            workspace.prepare_inputs({"task": True}, {"state": "snapshot"}, {"frame": True})
            script = (
                "import os, pathlib, socket, sys, scipy, sympy\n"
                "assert not any(k.endswith(('_KEY', '_TOKEN')) for k in os.environ)\n"
                "assert not pathlib.Path('/etc/passwd').exists()\n"
                "assert 'snapshot' in pathlib.Path('/inputs/state.json').read_text()\n"
                "try:\n pathlib.Path('/inputs/state.json').write_text('changed')\n"
                "except OSError: pass\n"
                "else: raise AssertionError('Writable input')\n"
                "assert not socket.if_nameindex() or all(name == 'lo' for _, name in socket.if_nameindex())\n"
                "print(sys.argv[1])\n"
                "print('x' * 80000)\n"
                "print('y' * 80000, file=sys.stderr)\n"
            )
            self.assertTrue(workspace.call("write_file", {"path": "probe.py", "content": script}, 1)["execution_ok"])
            with patch.dict(os.environ, {"OPENAI_API_KEY": "parent-only", "RULER_EDIT_TOKEN": "parent-only"}):
                result = workspace.call("run_python", {"path": "probe.py", "args": ["argument"]}, 2)
                bash = workspace.call("run_bash", {"command": "env; ls /inputs"}, 3)
            self.assertTrue(result["execution_ok"], result["stderr"][:300])
            self.assertTrue(result["stdout"].startswith("argument\n"))
            self.assertEqual(len(result["stdout"]), MAX_OUTPUT)
            self.assertEqual(result["truncated"], {"stdout": True, "stderr": True})
            self.assertTrue(bash["execution_ok"])
            self.assertNotIn("parent-only", bash["stdout"])
            self.assertIn("prediction.npz", bash["stdout"])
            workspace.call("write_file", {"path": "sleep.py", "content": "import time; time.sleep(10)"}, 4)
            result = workspace.call("run_python", {"path": "sleep.py", "timeout_seconds": .2}, 5)
            self.assertEqual(result["stop_reason"], "timeout")
            self.assertFalse(result["execution_ok"])
            with self.assertRaisesRegex(ValueError, "Timeout"):
                workspace.call("run_python", {"path": "sleep.py", "timeout_seconds": 61}, 6)
