"""Recover display-only chat text without exposing archived request payloads."""

import json


def text_content(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(part["text"] for part in content
                         if isinstance(part, dict) and part.get("type") == "text"
                         and isinstance(part.get("text"), str))
    return ""


def trajectory_rows(directory):
    path = directory / "agent/trajectory.jsonl"
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    # The worker may still be writing the final JSONL record.
                    continue
                if isinstance(row, dict):
                    yield row


def chat_history(job, directory):
    events = list(job.get("events", []))
    requests = {row.get("turn"): row["id"] for row in events if row["kind"] == "request"}
    replies, messages = [], []

    def position(text, boundary, *, reply=False):
        if reply:
            candidates = [row for row in events if row["id"] < boundary
                          and row["id"] > (replies[-1].get("event_id", -1) if replies else -1)
                          and row["kind"] == "message" and row.get("role") != "assistant"
                          and row.get("text") == text]
        else:
            end = min((value for value in requests.values() if value > boundary), default=len(events))
            candidates = [row for row in events if boundary < row["id"] < end
                          and row["kind"] == "message" and row.get("role") != "user"
                          and isinstance(row.get("text"), str)
                          and row["text"] == text]
        if candidates:
            return {"text": text, "event_id": candidates[-1 if reply else 0]["id"]}
        return {"text": text, "before_event_id": boundary if reply else boundary + 1}

    for row in trajectory_rows(directory):
        payload = row.get("payload", {})
        turn = payload.get("turn")
        boundary = requests.get(turn)
        if boundary is None:
            boundary = next((item["id"] for item in events
                             if item.get("time", 0) >= row.get("time_unix", float("inf"))),
                            len(events))
        if row.get("event") == "request":
            # Human replies are strings. Initial instructions and automatic
            # image observations are multipart user messages, not human turns.
            human = [item["content"] for item in payload.get("messages", [])
                     if item.get("role") == "user" and isinstance(item.get("content"), str)]
            for text in human[len(replies):]:
                replies.append(position(text, boundary, reply=True))
        elif row.get("event") == "response":
            choices = payload.get("response", {}).get("choices") or []
            text = text_content(choices[0].get("message", {}).get("content")) if choices else ""
            if text:
                messages.append({**position(text, boundary), "turn": turn})

    # Resume persists this list before launching the worker, so queued, failed
    # and cancelled continuations retain the accepted reply as well.
    for saved in job.get("agent_replies", [])[len(replies):]:
        item = {"text": saved["text"]}
        if isinstance(saved.get("event_id"), int):
            item["event_id"] = saved["event_id"]
        else:
            item["before_event_id"] = saved.get("before_event_id", len(events))
        replies.append(item)
    return replies, messages
