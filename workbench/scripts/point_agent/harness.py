"""Transactional tools and append-only, image-backed review artifacts."""

from __future__ import annotations

import ast
import copy
import hashlib
import io
import json
import math
import re
import shutil
import time
from pathlib import Path

import numpy as np

from .geometry import Geometry, GeometryError, digest, finite, unit, warning
from .protocol import CONTROL_CONTRACT, PLAN_SCHEMA, PROTOCOL, WORKBENCH_DUAL_PROFILE
from .dual import paired_rulers
from .rendering import VERSION as RENDERER_VERSION, detail_bounds, focus_pixels, render_annotations
from .workspace import Workspace


WORKSPACE_TOOLS = {"read_file", "write_file", "list_files", "run_python", "run_bash"}
TEXT_ONLY_TOOLS = WORKSPACE_TOOLS | {"calculate", "report_progress", "ask_user"}


def dump(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,47}", value):
        raise ValueError("IDs must match [A-Za-z][A-Za-z0-9_]{0,47}")
    return value


def calculate(expression, values):
    """A bounded arithmetic AST, never eval or arbitrary Python."""
    if not isinstance(expression, str) or len(expression) > 512:
        raise ValueError("Expression must be a string of at most 512 characters")
    tree = ast.parse(expression, mode="eval")
    if len(list(ast.walk(tree))) > 128:
        raise ValueError("Expression too complex")

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in values:
            return float(values[node.id])
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        if isinstance(node, ast.BinOp):
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            funcs = {"abs": abs, "sqrt": math.sqrt, "min": min, "max": max}
            if node.func.id in funcs and 1 <= len(node.args) <= 8:
                return funcs[node.func.id](*[visit(a) for a in node.args])
        raise ValueError("Only scalar names, + - * /, abs/sqrt/min/max are permitted")

    result = visit(tree.body)
    if not math.isfinite(result) or abs(result) > 1e9:
        raise ValueError("Non-finite or excessive result")
    return result


class Harness:
    @classmethod
    def resume(cls, output: Path):
        self = cls.__new__(cls)
        self.output = output
        task = json.loads((output / "input_task.json").read_text())
        self.state = json.loads((output / "state.json").read_text())
        if self.state.get("harness_protocol") != PROTOCOL:
            raise ValueError(f"Cannot resume an older control/depth policy as {PROTOCOL}; create a new run")
        self.geometry = Geometry(output / task["image"], output / task["prediction"],
                                 task.get("depth_input_size"))
        if self.geometry.frame != json.loads((output / "frame.json").read_text()):
            raise ValueError("Resume frame differs from frozen run inputs")
        self.task = json.loads((output / "task.json").read_text())
        if self.task.get("interaction_profile") != WORKBENCH_DUAL_PROFILE:
            raise ValueError("Unknown interaction profile")
        if self.state["status"] == "submitted" or (output / "submission.json").exists():
            raise ValueError("Cannot resume an already submitted run")
        self.events = [json.loads(line) for line in (output / "trajectory.jsonl").read_text().splitlines()]
        previous = self.state["status"]
        self.state["status"] = "running"
        self.delivered_revision = None
        self.latest_frame = None
        self.workspace = Workspace(output)
        self.snapshot()
        self.record("resumed", {"previous_status": previous,
                               "context": "continue saved conversation with the user's reply",
                               "implementation_sha256": {
                                   p.name: digest(p) for p in Path(__file__).parent.glob("*.py")}})
        return self

    def __init__(self, task_path: Path, output: Path):
        raw = json.loads(task_path.read_text())
        # Explicit allowlist prevents accidental exposure of dataset annotations.
        allowed = {"schema", "task_id", "instruction", "image", "prediction",
                   "depth_input_size", "reference", "sketches", "interaction_profile",
                   "editing_mode", "preserved_ruler"}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"Unknown public task fields: {sorted(unknown)}")
        if raw.get("schema") != "point_agent_task_v1":
            raise ValueError("Expected schema point_agent_task_v1")
        if raw.get("interaction_profile") != WORKBENCH_DUAL_PROFILE:
            raise ValueError("Unknown interaction profile")
        if not isinstance(raw.get("instruction"), str) or not raw["instruction"].strip():
            raise ValueError("A complete user instruction is required")
        self.geometry = Geometry(
            (task_path.parent / raw["image"]).resolve(),
            (task_path.parent / raw["prediction"]).resolve(), raw.get("depth_input_size"))
        self.output = output
        output.mkdir(parents=True, exist_ok=False)
        (output / "frames").mkdir()
        cached_rgb = output / ("input_rgb" + self.geometry.image_path.suffix.lower())
        cached_prediction = output / "input_prediction.npz"
        shutil.copyfile(self.geometry.image_path, cached_rgb)
        shutil.copyfile((task_path.parent / raw["prediction"]).resolve(), cached_prediction)
        if (digest(cached_rgb) != self.geometry.image_hash or
                digest(cached_prediction) != self.geometry.prediction_hash):
            raise ValueError("Input files changed while snapshotting")
        self.geometry.image.save(output / "source.png")
        self.task = {key: raw[key] for key in ("schema", "task_id", "instruction", "sketches",
                                              "interaction_profile", "editing_mode",
                                              "preserved_ruler") if key in raw}
        if self.task.get("editing_mode", "auto") not in ("auto", "move", "resize", "move_resize"):
            raise ValueError("Unknown editing mode")
        self.state = {"harness_protocol": PROTOCOL, "control_contract": CONTROL_CONTRACT,
                      "revision": 0, "points": {}, "scalars": {},
                      "relations": {}, "references": {}, "edits": {}, "status": "running"}
        self.delivered_revision = None
        self.events = []
        self.latest_frame = None
        self.workspace = Workspace(output)
        if raw.get("reference"):
            ref = raw["reference"]
            self._set_reference("user_reference", ref["R0"], ref["R1"], locked=True)
        for sketch in self.task.get("sketches", []):
            if not isinstance(sketch.get("label"), str) or not 2 <= len(sketch["pixels"]) <= 4096:
                raise ValueError("Sketch requires label and 2..4096 source-pixel vertices")
            for pixel in sketch["pixels"]:
                self.geometry.pixel(pixel)
            if set(sketch) - {"label", "pixels", "role", "id"}:
                raise ValueError("Unknown sketch fields")
            if "role" in sketch or "id" in sketch:
                if sketch.get("role") != "target_ruler_intent" or not re.fullmatch(
                        r"S[1-9][0-9]{0,5}", str(sketch.get("id", ""))):
                    raise ValueError("Intent sketch requires a stable role and S identifier")
        dump(output / "task.json", self.task)
        dump(output / "frame.json", self.geometry.frame)
        dump(output / "inputs.json", {
            "task_path": str(task_path.resolve()), "image": str(cached_rgb.resolve()),
            "prediction": str(cached_prediction.resolve()),
            "original_image": str(self.geometry.image_path),
            "original_prediction": str((task_path.parent / raw["prediction"]).resolve()),
            "implementation_sha256": {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        })
        dump(output / "input_task.json", {
            **raw, "image": cached_rgb.name, "prediction": cached_prediction.name,
        })
        self.snapshot()
        self.record("initialized", {"task": self.task, "state": self.state})

    def record(self, event, payload):
        row = {"seq": len(self.events), "time_unix": time.time(), "event": event,
               "payload": copy.deepcopy(payload)}
        with (self.output / "trajectory.jsonl").open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
        self.events.append(row)

    def snapshot(self):
        dump(self.output / "state.json", self.state)

    def point(self, name):
        if name not in self.state["points"]:
            raise ValueError(f"Unknown measured point {name}")
        measured = self.state["points"][name]
        if measured["xyz"] is None:
            raise GeometryError("measurement_depth_unavailable",
                                f"Measurement {name} is retained but has no center depth.",
                                point_diagnostics={name: measured})
        return np.asarray(measured["xyz"])

    def scalar(self, expression):
        return calculate(expression, self.state["scalars"])

    def immutable(self, collection, name, value):
        identifier(name)
        if name in self.state[collection]:
            raise ValueError(f"{name} already exists; use a new ID for a revised measurement")
        self.state[collection][name] = value

    def _set_reference(self, reference_id, R0, R1, locked=False):
        a, b = self.geometry.lift(R0), self.geometry.lift(R1)
        quality = self.geometry.segment_quality(R0, R1)
        length = (float(np.linalg.norm(np.asarray(b["xyz"])-a["xyz"]))
                  if a["xyz"] is not None and b["xyz"] is not None else None)
        warnings = [dict(w, control=key) for key, value in (("R0", a), ("R1", b))
                    for w in value["quality"]["warnings"]]
        if self.geometry.span(R0, R1) < 64:
            warnings.append(warning("short_reference", "Reference span is below 64px; accepted with diagnostics."))
        if length is None or length < 1e-8:
            warnings.append(warning("reference_not_constructible",
                                    "Reference pixels are retained but currently have no usable nonzero 3-D baseline."))
        self.immutable("references", reference_id, {
            "R0": a["pixel"], "R1": b["pixel"], "length": length, "locked": locked,
            "segment_quality": quality, "lifted": {"R0": a, "R1": b}, "warnings": warnings,
            "constructible": length is not None and length >= 1e-8,
        })
        if length is not None:
            self.immutable("scalars", reference_id, length)
        return self.state["references"][reference_id]

    def dispatch(self, name, args):
        if self.state["status"] != "running":
            raise ValueError("Run is already terminal")
        if name in WORKSPACE_TOOLS:
            self.workspace.prepare_inputs(self.task, self.state, self.geometry.frame)
            return self.workspace.call(name, args, len(self.events))
        if name == "report_progress":
            text = args["text"].strip()
            if not text:
                raise ValueError("Progress text cannot be blank")
            return {"text": text, "state_unchanged": True}
        if name == "ask_user":
            question, options = args["question"].strip(), [option.strip() for option in args["options"]]
            if not question or not all(options) or len(set(options)) != len(options):
                raise ValueError("Provide a question and distinct, nonblank options")
            return {"question": question, "options": options, "awaiting_answer": True}
        if name == "inspect_region":
            bounds = finite(args["bounds"], (4,))
            x0, y0, x1, y1 = bounds
            if not (0 <= x0 < x1 <= self.geometry.width and 0 <= y0 < y1 <= self.geometry.height):
                raise ValueError("Crop bounds must be within the original source image")
            if x1-x0 < 8 or y1-y0 < 8:
                raise ValueError("Crop must be at least 8x8 source pixels")
            return {"bounds": bounds.tolist(), "annotated": args.get("annotated", True),
                    "state_unchanged": True, "coordinate_frame": "original_source_pixels"}
        if name == "measure_points":
            if not 1 <= len(args["points"]) <= 32:
                raise ValueError("Measure 1..32 points per call")
            results = {}
            for item in args["points"]:
                result = self.geometry.lift(item["pixel"])
                self.immutable("points", item["id"], result)
                results[item["id"]] = result
            return results
        if name == "measure_relation":
            delta = self.point(args["end"]) - self.point(args["start"])
            result = {"vector": delta.tolist(), "distance": float(np.linalg.norm(delta))}
            if args.get("axis_start") or args.get("axis_end"):
                axis = unit(self.point(args["axis_end"]) - self.point(args["axis_start"]))
                result["signed_projection"] = float(delta @ axis)
            value = result.get("signed_projection", result["distance"])
            self.immutable("scalars", args["id"], value)
            result["stored_scalar"] = value
            self.immutable("relations", args["id"], {
                **result, "start": args["start"], "end": args["end"],
            })
            return result
        if name == "calculate":
            value = self.scalar(args["expression"])
            self.immutable("scalars", args["id"], value)
            return {"id": args["id"], "value": value}
        if name == "set_reference":
            if "user_reference" in self.state["references"]:
                raise ValueError("User reference is locked; use user_reference")
            return self._set_reference(args["id"], args["R0"], args["R1"])
        if name == "preview_edit":
            return self.preview_edit(args)
        if name == "remove_edit":
            return {"removed": self.state["edits"].pop(args["id"])}
        if name == "submit_plan":
            if not self.state["edits"]:
                raise ValueError("Cannot submit an empty plan")
            if args["reviewed_revision"] != self.state["revision"] or self.delivered_revision != self.state["revision"]:
                raise ValueError("Review the latest rendered revision in a subsequent model turn before submitting")
            self.validate_editable_plan()
            for edit in self.state["edits"].values():
                if not isinstance(edit.get("edit_prompt"), str) or not edit["edit_prompt"].strip():
                    raise ValueError("Each workbench edit requires a reviewed edit_prompt")
            self.state["status"] = "submitted"
            return {"status": "submitted", "revision": self.state["revision"], "summary": args["summary"],
                    "control_contract": CONTROL_CONTRACT, "quality_warnings_do_not_block_submission": True}
        raise ValueError(f"Unknown tool {name}")

    def preview_edit(self, args):
        edit_id = identifier(args["id"])
        object_id = identifier(args["object_id"])
        if any(e["object_id"] == object_id and key != edit_id for key, e in self.state["edits"].items()):
            raise ValueError("One source-frame edit per object; replace its existing edit ID")
        mode = args["mode"]
        kind = args["kind"]
        if kind not in ("move", "resize"):
            raise ValueError("kind must be move or resize")
        if mode != "ruler":
            raise GeometryError("five_point_controls_required",
                                "All target rulers require R0/R1/A/B/P, ratio and fraction. Compute candidate math in Python, then choose source controls.")
        reference = self.state["references"][args["reference_id"]]
        controls = {key: self.geometry.pixel(args[key]).tolist() for key in ("A", "B", "P")}
        controls.update({key: reference[key] for key in ("R0", "R1")})
        ruler = self.geometry.ruler(controls, self.scalar(args["length_ratio"]), args["anchor_fraction"], kind)
        if "M" in args:
            ruler["M"] = self.geometry.pixel(args["M"]).tolist()
        edit = {"id": edit_id, "object_id": object_id, "kind": kind, "mode": mode,
                "description": args["description"], "ruler": ruler, "arguments": args,
                "control_contract": CONTROL_CONTRACT}
        if "edit_prompt" in args:
            edit_prompt = args["edit_prompt"].strip()
            if not edit_prompt:
                raise ValueError("edit_prompt cannot be blank")
            edit["edit_prompt"] = edit_prompt
        prompt_en = args.get("edit_prompt_en", "")
        if not isinstance(prompt_en, str) or not prompt_en.strip() or len(prompt_en) > 4000:
            raise ValueError("Provide a nonempty English editor instruction")
        edit["edit_prompt_en"] = prompt_en.strip()
        if "companion" in args or "coupling" in args:
            other = args["companion"]
            controls2 = {key: self.geometry.pixel(other[key]).tolist() for key in ("A", "B", "P")}
            controls2.update({key: reference[key] for key in ("R0", "R1")})
            second = self.geometry.ruler(controls2, self.scalar(other["length_ratio"]),
                                         other["anchor_fraction"], other["kind"])
            edit["companion"] = {"kind": other["kind"], "ruler": second}
            edit["coupling"] = copy.deepcopy(args["coupling"])
            edit["dual_rulers"] = paired_rulers(self.geometry, edit, edit["companion"], edit["coupling"])
        self.validate_workbench_mode(edit)
        visual_ids = self.state.setdefault("visual_edit_ids", {})
        if edit_id not in visual_ids:
            visual_ids[edit_id] = max(visual_ids.values(), default=0)+1
        self.state["edits"][edit_id] = edit
        return edit

    def validate_workbench_mode(self, edit):
        mode = self.task.get("editing_mode", "auto")
        actual = "move_resize" if edit.get("companion") else edit["kind"]
        if mode != "auto" and mode != actual:
            raise ValueError(f"The user selected {mode}; the preview uses {actual}")
        preserved = self.task.get("preserved_ruler")
        if preserved:
            candidates = [edit] + ([edit["companion"]] if edit.get("companion") else [])
            candidate = next((item for item in candidates if item["kind"] == preserved["kind"]), None)
            if candidate is None:
                raise ValueError("The user ruler must be retained")
            ruler = candidate["ruler"]
            if (ruler["controls"] != preserved["pixels"]
                    or ruler["target_length_ratio_d"] != preserved["target_length_ratio_d"]
                    or ruler["anchor_fraction"] != preserved["anchor_fraction"]):
                raise ValueError("Do not modify the user's preserved ruler")

    def validate_editable_plan(self):
        """Reject bypasses/stale geometry, never quality warnings."""
        for name, edit in self.state["edits"].items():
            if edit.get("mode") != "ruler" or edit.get("control_contract") != CONTROL_CONTRACT:
                raise GeometryError("five_point_controls_required", f"{name} is not a user-editable five-point ruler")
            args, ruler = edit["arguments"], edit["ruler"]
            prompt = edit.get("edit_prompt")
            reviewed_prompt = args.get("edit_prompt")
            if (not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2000
                    or not isinstance(reviewed_prompt, str) or prompt != reviewed_prompt.strip()):
                raise ValueError(f"{name}: editor instruction differs from the reviewed preview")
            if edit["kind"] != args["kind"]:
                raise GeometryError("operation_binding_mismatch", f"{name}: kind differs from preview arguments")
            reference = self.state["references"][args["reference_id"]]
            controls = ruler["controls"]
            for key in ("R0", "R1"):
                if controls[key] != reference[key]:
                    raise GeometryError("reference_binding_mismatch", f"{name}: {key} differs from its reference")
            for key in ("A", "B", "P"):
                if controls[key] != self.geometry.pixel(args[key]).tolist():
                    raise GeometryError("control_binding_mismatch", f"{name}: {key} differs from preview arguments")
            if (ruler["target_length_ratio_d"] != self.scalar(args["length_ratio"]) or
                    ruler["anchor_fraction"] != args["anchor_fraction"]):
                raise GeometryError("control_parameter_mismatch", f"{name}: ratio/anchor fraction differs from preview")
            rebuilt = self.geometry.ruler(controls, ruler["target_length_ratio_d"],
                                          ruler["anchor_fraction"], edit["kind"])
            for key in ("endpoints", "midpoint", "direction", "length", "reference_length", "target_pixels"):
                if not np.allclose(finite(ruler[key]), finite(rebuilt[key]), atol=1e-9, rtol=1e-9):
                    raise GeometryError("ruler_rebuild_mismatch", f"{name}: {key} does not reconstruct from public controls")
            if ruler.get("sampling_policy") != rebuilt["sampling_policy"]:
                raise GeometryError("sampling_policy_mismatch", f"{name}: inconsistent depth sampling policy")
            if edit.get("edit_prompt_en") != args.get("edit_prompt_en", "").strip():
                raise ValueError("English prompt differs from reviewed preview")
            self.validate_workbench_mode(edit)
            if edit.get("companion"):
                other = args["companion"]
                second_controls = {**{k: reference[k] for k in ("R0", "R1")},
                                   **{k: self.geometry.pixel(other[k]).tolist() for k in ("A", "B", "P")}}
                second = self.geometry.ruler(second_controls, self.scalar(other["length_ratio"]),
                                             other["anchor_fraction"], other["kind"])
                rebuilt_pair = paired_rulers(self.geometry, edit,
                                             {"kind": other["kind"], "ruler": second}, args["coupling"])
                if edit["companion"]["ruler"] != second or edit["dual_rulers"] != rebuilt_pair:
                    raise ValueError("Companion differs from reviewed source controls")

    def editable_controls(self):
        return {
            name: {"control_contract": CONTROL_CONTRACT, "object_id": edit["object_id"], "kind": edit["kind"],
                   "pixels": copy.deepcopy(edit["ruler"]["controls"]),
                   "target_length_ratio_d": edit["ruler"]["target_length_ratio_d"],
                   "anchor_fraction": edit["ruler"]["anchor_fraction"],
                   "reference_id": edit["arguments"]["reference_id"],
                   "reference_locked": self.state["references"][edit["arguments"]["reference_id"]]["locked"],
                   "sampling_policy": edit["ruler"]["sampling_policy"],
                   **({"M": edit["ruler"]["M"]} if "M" in edit["ruler"] else {}),
                   **({"edit_prompt": edit["edit_prompt"]} if "edit_prompt" in edit else {}),
                   **({"edit_prompt_en": edit["edit_prompt_en"]} if "edit_prompt_en" in edit else {}),
                   **({"companion": {
                       "kind": edit["companion"]["kind"],
                       "pixels": copy.deepcopy(edit["companion"]["ruler"]["controls"]),
                       "target_length_ratio_d": edit["companion"]["ruler"]["target_length_ratio_d"],
                       "anchor_fraction": edit["companion"]["ruler"]["anchor_fraction"],
                   }, "coupling": copy.deepcopy(edit["coupling"]),
                       "consistency": copy.deepcopy(edit["dual_rulers"]["consistency"])}
                      if edit.get("companion") else {})}
            for name, edit in self.state["edits"].items()
        }

    def render(self, tool_name=None, arguments=None):
        image, metadata = render_annotations(self.geometry.image, self.task, self.state)
        metadata["source_rgb_sha256"] = self.geometry.image_hash
        metadata["geometry_revision"] = self.state["revision"]
        def store(image, kind):
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            data = buffer.getvalue()
            signature = hashlib.sha256(data).hexdigest()
            path = f"frames/revision_{self.state['revision']:04d}_{RENDERER_VERSION}_{kind}_{signature[:12]}.png"
            (self.output / path).write_bytes(data)
            return path, signature

        name, signature = store(image, "overview")
        dump((self.output / name).with_suffix(".json"), metadata)
        self.annotation_metadata = metadata
        self.observations = [{
            "kind": "overview", "path": name, "sha256": signature, "revision": self.state["revision"],
            "renderer": RENDERER_VERSION, "image_size": list(image.size), "source_origin": [0, 0],
            "source_pixels_per_view_pixel": [1, 1], "source_size": list(image.size),
            "new_content": tool_name or "initial_or_resumed_state",
        }]
        args = arguments or {}
        annotated = args.get("annotated", True)
        if tool_name == "inspect_region":
            bounds = [math.floor(args["bounds"][0]), math.floor(args["bounds"][1]),
                      math.ceil(args["bounds"][2]), math.ceil(args["bounds"][3])]
        else:
            bounds = detail_bounds(focus_pixels(self.state, tool_name, args), metadata, *image.size)
        if bounds:
            base = image if annotated else self.geometry.image
            detail = base.crop(bounds)
            source_crop_size = detail.size
            from PIL import Image
            import cv2
            # Preserve integer pixel centers without a resize half-pixel offset.
            detail = Image.fromarray(cv2.warpAffine(
                np.asarray(detail), np.array([[2., 0., 0.], [0., 2., 0.]]),
                (source_crop_size[0]*2, source_crop_size[1]*2),
                flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
            detail_path, detail_hash = store(detail, "detail")
            self.observations.append({
                "kind": "detail", "path": detail_path, "sha256": detail_hash,
                "revision": self.state["revision"], "renderer": RENDERER_VERSION,
                "image_size": list(detail.size), "source_size": list(image.size),
                "source_crop": bounds, "source_origin": bounds[:2],
                "source_pixels_per_view_pixel": [.5, .5], "annotated": annotated,
                "coordinate_rule": "source_xy = source_origin + view_xy * 0.5; tool coordinates always use source_xy",
            })
        self.latest_frame = name
        return name

    def call(self, name, arguments):
        arguments = copy.deepcopy(arguments)
        before = copy.deepcopy(self.state)
        try:
            if not isinstance(arguments, dict):
                raise ValueError("Tool arguments must be an object")
            from jsonschema import Draft202012Validator
            from .agent import tools_for
            schema = next((t["function"]["parameters"] for t in tools_for()
                           if t["function"]["name"] == name), None)
            if schema is None:
                raise ValueError(f"Unknown tool {name}")
            errors = list(Draft202012Validator(schema).iter_errors(arguments))
            if errors:
                raise ValueError("Invalid tool arguments: " + errors[0].message)
            result = self.dispatch(name, arguments)
            if name not in TEXT_ONLY_TOOLS | {"submit_plan", "inspect_region"}:
                self.state["revision"] += 1
            frame = None if name in TEXT_ONLY_TOOLS else self.render(name, arguments)
            self.snapshot()
            response = {"ok": True, "revision": self.state["revision"], "result": result, "frame": frame}
            affected = ([p["id"] for p in arguments["points"]] if name == "measure_points" else
                        [arguments["id"]] if name in {"set_reference", "preview_edit", "remove_edit", "measure_relation"} else [])
            response["visual_change"] = {
                "operation": name, "affected_ids": affected,
                "geometry_revision_changed": self.state["revision"] != before["revision"],
                "source_rgb_edited": False, "new_observations": bool(frame),
            }
            if frame:
                response["annotations"] = self.annotation_metadata
                response["observations"] = self.observations
            else:
                response["observations"] = []
                response["visual_state_unchanged"] = True
            if name == "submit_plan":
                dump(self.output / "submission.json", {
                    "schema": PLAN_SCHEMA, "control_contract": CONTROL_CONTRACT, "frame": self.geometry.frame,
                    "task": self.task, "state": self.state, "summary": arguments["summary"],
                    "editable_controls": self.editable_controls(),
                })
        except (ValueError, KeyError, TypeError, ZeroDivisionError, SyntaxError, OverflowError, OSError) as error:
            self.state = before
            response = {"ok": False, "error": f"{type(error).__name__}: {error}",
                        "revision": self.state["revision"]}
            if isinstance(error, GeometryError):
                response["error_details"] = error.details
        self.record("tool", {"name": name, "arguments": arguments, **response})
        if name == "ask_user" and response["ok"]:
            self.state["question"] = response["result"]
            self.finish("needs_input", response["result"]["question"])
        return response

    def finish(self, status, detail):
        if self.state["status"] == "running":
            self.state["status"] = status
            self.snapshot()
        self.record("finished", {"status": self.state["status"], "detail": detail})
