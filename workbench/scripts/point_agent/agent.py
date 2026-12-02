"""Bounded OpenAI-compatible vision/tool loop with durable request logs."""

from __future__ import annotations

import base64
import json
import os
import time

from .harness import Harness, dump


# Provider settings come from the environment; the workbench passes its API settings here.
BASE_URL = os.environ.get("RULER_AGENT_BASE_URL") or os.environ.get("OPENAI_BASE_URL", "")
API_KEY = None
MODEL = os.environ.get("RULER_AGENT_MODEL") or "gpt-6-astra"

SYSTEM = """You are a visual measurement and edit-planning agent, not an image generator.
Interpret the user's exact dimensional requirement from the source RGB and optional sketches.
All coordinates are ORIGINAL IMAGE PIXELS [x,y], origin top-left, x right and y down.
Overlay labels are short: R0/R1 reference, A/B direction, P anchor, T0/T1 ruler
endpoints, Q1/Q2/... measured points. Multiple edits use numbered suffixes.
Coincident controls share a label, e.g. R0 / B or P / T0. Thin leader lines
connect label boxes to the exact control pixels. The tool's annotations.legend
maps every short label to its full identifier; label box positions are NOT control
coordinates. Overview images preserve the source image dimensions.
A +N suffix indicates additional coincident roles listed in annotations.legend.
Each visual observation has a kind. "overview" always preserves the full source
frame. "detail" is an additional 2x local crop, NOT a new scene or edited image.
For a detail, source_xy = source_origin + 0.5 * detail_xy. Always give tools
ORIGINAL source pixels, never crop-local or enlarged-display coordinates.
The tool provides the exact crop bounds and short-label mapping. Do not infer
point locations from text-box positions. Solid reference and dashed axis strokes
may share a segment; a shared-point label explicitly lists the coincident roles.
inspect_region lets you request a bounded source-image crop with or without
annotations when an overview/detail is insufficient. It does not change geometry.
Depth tools return one fixed predicted OpenCV camera frame: x right, y down, z forward.
Depth units are NOT guaranteed meters. Never infer physical vertical from camera y alone.
You may intentionally choose an edge or boundary. Depth quality is ADVISORY, not
an acceptance gate. Inspect the selected pixel's center depth, 5x5 patch matrix,
profiles, neighbor jumps, quantiles and warnings. Decide yourself whether to keep
or adjust the point; no smoothing or neighbor snapping is silently applied.
The selected depth is the nearest source pixel's CENTER sample, not the neighborhood
median. The quality record includes sample_pixel and requested_pixel. Median/MAD,
inverse-depth plane residual and possible layers are diagnostic, not alternate lifts.
A point with missing center depth is retained with xyz=null and full diagnostics;
you may inspect it or pick a nearby source pixel. Such a point cannot construct
a 3-D ruler until you choose a point with defined depth; never fabricate its depth.
Inspect each tool-rendered image and revise mistaken selections with new IDs.
Sketch polylines and their pixel coordinates express user intent; they are not trusted depth
samples. Never read depth at constructed ruler endpoints to change the ruler geometry.

Tools:
measure_points creates immutable named source measurements. measure_relation stores a distance,
or a SIGNED projection if an axis is supplied. calculate stores scalar expressions using these
names and reference IDs. Expressions support +,-,*,/,abs,sqrt,min,max (no Python or power).
set_reference creates a relative length unit from source pixels R0/R1 and returns
their detailed neighborhood diagnostics plus an advisory line profile.
If a user_reference is provided, it is locked: use it and do not redefine the unit.
References below 64 depth-input pixels receive a warning, not rejection.

EVERY target ruler must use the USER-EDITABLE FIVE-POINT INTERFACE:
preview_edit supports mode="ruler" ONLY. Select source pixels R0/R1 (through
reference_id), A, B, P; provide length_ratio and anchor_fraction explicitly.
A/B determine q=unit(B-A); P anchors the finite ruler; d=norm(R1-R0); L=ratio*d.
T0=P-alpha*L*q; T1=P+(1-alpha)*L*q. MOVE requires alpha=0 and L is displacement.
RESIZE allows alpha in [0,1] and L is final span. Optional M only identifies the object in 2D.
Edge points, nonplanar neighborhoods, missing intermediate line depth and short
baselines generate warnings, not automatic rejection. Only the five endpoint/anchor
depths must exist, R0/R1 and A/B must be nondegenerate, ratio must be positive,
alpha must be valid, and the constructed endpoints must have positive camera depth.
There is NO direct vector/endpoint submission path. You may compute arbitrary
candidate vectors/positions in your scripts, but must then choose source-image
controls that reconstruct the intended ruler. Do not pass virtual 3-D points as
source pixels or reuse projected target endpoints for depth. If no suitable five
controls can represent the request, explain the limitation instead of bypassing it.
The user must be able to adjust all five pixels plus ratio/fraction afterward.

There are no task-specific solvers. Formulate the user's constraints and choose your own
mathematical approach. You may write and execute Python or Bash as needed, inspect results,
correct your code, then use your solution to select five source controls and the
ratio/fraction for preview_edit. No task-specific solver is built into the harness.
Workspace tools:
write_file(path, content), read_file(path), list_files(): persistent files relative to /work.
run_python(path, args?, timeout_seconds?) executes your saved Python script.
run_bash(command, timeout_seconds?) executes arbitrary Bash within the isolated environment.
Python 3.10 with NumPy, SciPy, SymPy is available. The shell also has standard system utilities.
The current task, measurements and geometry metadata are refreshed before workspace calls:
/inputs/task.json, /inputs/state.json, /inputs/frame.json, /inputs/source.png,
/inputs/prediction.npz (source-RGB predicted depth and intrinsics).
/inputs and the runtime are read-only; /work is writable and /tmp is temporary.
Host files, dataset truth, harness source, credentials and network are NOT accessible.
Use file paths relative to /work for read/write tools. In scripts/Bash, absolute /inputs paths
are allowed. Work files and script stdout/stderr are retained for human inspection.
Commands have at most 60 seconds, bounded output, file and process resource limits.
Check execution_ok and exit_code: a tool response alone does not imply your script succeeded.
File/code tools do not change the geometry revision or render a new image.
calculate also returns text only. A successful numerical calculation is not a
new visual observation; create/update geometry with preview_edit to inspect it.
Workspace state.json is only a read-only snapshot; modifying a /work copy does not change
the actual measured state or submit an edit. Use the geometry tools for those changes.

Measure before inferring a numerical relation. Be explicit about measurement scope, stable
anchor correspondence and unsupported/ambiguous requests. Do not invent occluded geometry.
A geometry overlay is NOT a simulated edited image. Collision, object deformation, segmentation,
surface semantics and support are not automatically verified. Multi-object plans are simultaneous
in the ORIGINAL source frame, not sequential re-estimation from rendered images.
All measurable points, scalars and references are immutable; use new IDs when correcting them.

After each change inspect the returned image. submit_plan requires the latest reviewed_revision
from an image returned in an EARLIER model turn. Do not submit in the same turn as a modification.
Provide concise observable decisions, not a hidden reasoning trace. If the requirement is
ambiguous or impossible, explain and do not submit a fabricated plan.
"""


def obj(properties, required=None):
    return {"type": "object", "properties": properties,
            "required": list(properties) if required is None else required, "additionalProperties": False}


TEXT = {"type": "string"}
PIXEL = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
TIMEOUT = {"type": "number", "exclusiveMinimum": 0, "maximum": 60}


def tool(name, description, parameters):
    return {"type": "function", "function": {
        "name": name, "description": description, "parameters": parameters,
    }}


TOOLS = [
    tool("measure_points", "Record 1..32 source pixels; return center-depth XYZ or null, full local depth diagnostics and advisory warnings. Edge points are allowed.", obj({
        "points": {"type": "array", "minItems": 1, "maxItems": 32, "items": obj({"id": TEXT, "pixel": PIXEL})},
    })),
    tool("measure_relation", "Store Euclidean distance or signed axis projection as a scalar.", obj({
        "id": TEXT, "start": TEXT, "end": TEXT, "axis_start": TEXT, "axis_end": TEXT,
    }, ["id", "start", "end"])),
    tool("calculate", "Compute a named scalar from existing scalar/reference IDs.", obj({
        "id": TEXT, "expression": TEXT,
    })),
    tool("inspect_region", "Inspect a source-pixel crop, with a full-frame overview and explicit coordinate mapping.", obj({
        "bounds": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
                   "description": "[x0,y0,x1,y1] in original source pixels"},
        "annotated": {"type": "boolean"},
    }, ["bounds"])),
    tool("set_reference", "Record R0/R1 reference pixels and advisory depth diagnostics. Low quality never rejects selection; user_reference is locked.", obj({
        "id": TEXT, "R0": PIXEL, "R1": PIXEL,
    })),
    tool("write_file", "Write a UTF-8 file in the isolated persistent /work directory.", obj({
        "path": TEXT, "content": {"type": "string", "maxLength": 16000},
    })),
    tool("read_file", "Read a UTF-8 file relative to /work; output is bounded.", obj({"path": TEXT})),
    tool("list_files", "List /work files and sizes.", obj({})),
    tool("run_python", "Execute your own saved Python script; inspect exit code and stdout/stderr.", obj({
        "path": TEXT, "args": {"type": "array", "items": TEXT, "maxItems": 32}, "timeout_seconds": TIMEOUT,
    }, ["path"])),
    tool("run_bash", "Execute Bash in the isolated workspace, without host/network access.", obj({
        "command": {"type": "string", "maxLength": 16000}, "timeout_seconds": TIMEOUT,
    }, ["command"])),
    tool("preview_edit", "Create/replace an edit and return a geometry overlay for visual review.", obj({
        "id": TEXT, "object_id": TEXT, "description": TEXT,
        "kind": {"type": "string", "enum": ["move", "resize"]},
        "mode": {"type": "string", "enum": ["ruler"]},
        "reference_id": TEXT, "A": PIXEL, "B": PIXEL, "P": PIXEL, "M": PIXEL,
        "length_ratio": TEXT, "anchor_fraction": {"type": "number", "minimum": 0, "maximum": 1},
    }, ["id", "object_id", "description", "kind", "mode", "reference_id", "A", "B", "P",
        "length_ratio", "anchor_fraction"])),
    tool("remove_edit", "Remove a candidate edit before resubmitting a plan.", obj({"id": TEXT})),
    tool("submit_plan", "Submit only reviewed, reconstructible five-point rulers. Rebuilds all rulers from public controls; quality warnings are allowed.", obj({
        "reviewed_revision": {"type": "integer", "minimum": 0}, "summary": TEXT,
    })),
]

def tools_for():
    """Build the workbench tool contract for single and paired rulers."""
    import copy
    tools = copy.deepcopy(TOOLS)
    preview = next(t["function"] for t in tools if t["function"]["name"] == "preview_edit")
    preview["parameters"]["properties"]["edit_prompt"] = {
        "type": "string", "minLength": 1, "maxLength": 2000,
        "description": "Object-specific edit instruction: target, action, unchanged confusable objects; geometry is supplied by the visual cues, not repeated as math.",
    }
    preview["parameters"]["required"].append("edit_prompt")
    preview["parameters"]["properties"].update({
        "edit_prompt_en": {"type": "string", "minLength": 1, "maxLength": 4000,
                           "description": "Faithful English image-editor instruction; edit_prompt is its Chinese counterpart."},
        "companion": obj({
            "kind": {"type": "string", "enum": ["move", "resize"]},
            "A": PIXEL, "B": PIXEL, "P": PIXEL,
            "length_ratio": TEXT,
            "anchor_fraction": {"type": "number", "minimum": 0, "maximum": 1},
        }),
        "coupling": obj({
            "type": {"type": "string", "enum": ["final_extent", "translated_span"]},
            "source_start": PIXEL, "source_end": PIXEL,
            "transport_resize": {"type": "boolean"},
            "description": {"type": "string", "minLength": 1, "maxLength": 1000},
        }),
    })
    preview["parameters"]["required"].extend(["M", "edit_prompt_en"])
    tools.append(tool("report_progress", "Tell the user a brief observable action or outcome, not private reasoning. Does not change geometry.", obj({
        "text": {"type": "string", "minLength": 1, "maxLength": 600},
    })))
    tools.append(tool("ask_user", "Pause and ask the person one question, offering short answer options. Use only when the plan cannot proceed without their answer.", obj({
        "question": {"type": "string", "minLength": 1, "maxLength": 2000},
        "options": {"type": "array", "minItems": 2, "maxItems": 4,
                    "items": {"type": "string", "minLength": 1, "maxLength": 200}},
    })))
    return tools


def restored_messages(output):
    """Rebuild the archived conversation, replacing image hashes with the saved images."""
    import hashlib
    messages = json.loads((output / "conversation.json").read_text())
    images = {hashlib.sha256(path.read_bytes()).hexdigest(): path
              for path in [output / "source.png", *sorted((output / "frames").glob("*.png"))] if path.is_file()}
    for message in messages:
        if isinstance(message.get("content"), list):
            for index, part in enumerate(message["content"]):
                if part["type"] == "image_sha256":
                    if part["sha256"] not in images:
                        raise ValueError("Archived observation is missing; cannot restore conversation")
                    message["content"][index] = image_part(images[part["sha256"]])
    return messages


def image_part(path):
    return {"type": "image_url", "image_url": {
        "url": "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode(),
        "detail": "high",
    }}


def observation_parts(harness, observations):
    parts = []
    for observation in observations:
        parts.append({"type": "text", "text": "Image observation metadata: " + json.dumps(observation)})
        parts.append(image_part(harness.output / observation["path"]))
    return parts


def archived_messages(messages):
    """Store image hashes instead of duplicating base64 on disk; frames remain local."""
    import hashlib
    result = []
    for message in messages:
        item = dict(message)
        if isinstance(item.get("content"), list):
            content = []
            for part in item["content"]:
                if part["type"] == "image_url":
                    data = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
                    content.append({"type": "image_sha256", "sha256": hashlib.sha256(data).hexdigest()})
                else:
                    content.append(part)
            item["content"] = content
        result.append(item)
    return result


def run(harness: Harness, model=MODEL, base_url=BASE_URL, api_key=API_KEY,
        max_turns=24, timeout=180, client=None, system_suffix="", reply=None):
    if max_turns < 1 or timeout <= 0:
        raise ValueError("Positive max_turns and timeout required")
    if client is None:
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not base_url or not api_key:
            raise ValueError("Configure an API key and base URL")
        from openai import OpenAI
        client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
    initial_frame = harness.render()
    system_prompt = SYSTEM + ("\n\n" + system_suffix if system_suffix else "")
    tools = tools_for()
    visible = {
        "task": harness.task, "image_size": list(harness.geometry.image.size),
        "depth_input_size": harness.geometry.input_size.tolist(),
        "state": harness.state,
        "annotation_legend": harness.annotation_metadata["legend"],
    }
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [
            {"type": "text", "text": json.dumps(visible, ensure_ascii=False)},
            image_part(harness.output / "source.png"), *observation_parts(harness, harness.observations),
        ]},
    ]
    first_turn = 1
    if reply is not None:
        # Continue the same conversation after the person answers a question.
        messages = restored_messages(harness.output)
        messages[0] = {"role": "system", "content": system_prompt}
        messages.append({"role": "user", "content": reply})
        harness.state.pop("question", None)
        first_turn += sum(event["event"] == "request" for event in harness.events)
    harness.record("agent_config", {"model": model, "base_url": base_url, "max_turns": max_turns,
                                   "timeout": timeout, "tools": tools, "system_prompt": system_prompt,
                                   "harness_protocol": harness.state["harness_protocol"],
                                   "visual_protocol": harness.annotation_metadata["renderer"],
                                   "workspace_policy": harness.workspace.policy(),
                                   "frame": initial_frame})
    latest_observations = harness.observations
    try:
        for turn in range(first_turn, max_turns+1):
            harness.delivered_revision = harness.state["revision"]
            harness.record("request", {"turn": turn, "messages": archived_messages(messages),
                                       "latest_observations": latest_observations})
            dump(harness.output / "conversation.json", archived_messages(messages))
            started = time.monotonic()
            response = client.chat.completions.create(
                model=model, messages=messages, tools=tools, tool_choice="auto",
                parallel_tool_calls=False, max_completion_tokens=8192,
            )
            harness.record("response", {
                "turn": turn, "elapsed_sec": time.monotonic()-started,
                "response": response.model_dump(mode="json"),
            })
            if not response.choices:
                raise ValueError("API returned no choices")
            choice = response.choices[0]
            if choice.finish_reason in ("length", "content_filter"):
                raise ValueError(f"Incomplete model response: {choice.finish_reason}")
            message = choice.message
            assistant = {"role": "assistant", "content": message.content}
            if getattr(message, "reasoning_content", None) is not None:
                assistant["reasoning_content"] = message.reasoning_content
            calls = message.tool_calls or []
            if calls:
                assistant["tool_calls"] = [call.model_dump(exclude_none=True) for call in calls]
            messages.append(assistant)
            if not calls:
                question = message.content or "No tool call returned"
                harness.state["question"] = {"question": question, "options": []}
                harness.finish("needs_input", question)
                break
            observations = []
            for call in calls:
                try:
                    arguments = json.loads(call.function.arguments)
                except (ValueError, TypeError) as error:
                    result = {"ok": False, "error": f"Invalid JSON arguments: {error}"}
                    harness.record("invalid_arguments", {"tool_call": call.model_dump(), **result})
                else:
                    result = harness.call(call.function.name, arguments)
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": json.dumps(result, ensure_ascii=False)})
                if result.get("observations"):
                    observations = result["observations"]
            if harness.state["status"] in ("submitted", "needs_input"):
                break
            # Images follow all tool results; no illegal image payload in a tool message.
            if observations:
                latest_observations = observations
                messages.append({"role": "user", "content": [
                    {"type": "text", "text": f"Inspect the latest geometry overlay, revision {harness.state['revision']}. "
                     "These are source-frame observations, not edited RGB. Overview uses original pixels. "
                     "A detail crop is an additional magnified view with the explicit mapping below. "
                     "Correct controls or submit this reviewed revision."},
                    *observation_parts(harness, observations),
                ]})
            print(f"turn={turn} revision={harness.state['revision']} tools={[c.function.name for c in calls]}", flush=True)
        else:
            harness.finish("budget_exhausted", f"Maximum {max_turns} model turns reached; no auto-submit")
    except KeyboardInterrupt:
        harness.finish("interrupted", "KeyboardInterrupt")
        raise
    except Exception as error:
        # Do not persist exception bodies that can contain gateway credentials.
        harness.finish("api_or_runtime_error", type(error).__name__)
        raise
    finally:
        dump(harness.output / "conversation.json", archived_messages(messages))
        harness.record("run_status", {"status": harness.state["status"]})
    return harness.state["status"]
