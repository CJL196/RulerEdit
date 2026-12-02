"""Compact source-frame annotations with shared-point labels and leader lines."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


VERSION = "compact_labels_v2"
COLORS = {
    "reference": "#53dbe5", "axis": "#d6a2ff", "anchor": "#ffb574",
    "target": "#ffe477", "measurement": "#f0f3f4", "relation": "#b8c5ce",
    "sketch": "#e5a25c",
}
EDIT_COLORS = ["#ffe477", "#81e3b5", "#85c4ff", "#ffabbc", "#d4b0ff"]


def intersects(a, b, gap=0):
    return a[0] < b[2]+gap and a[2]+gap > b[0] and a[1] < b[3]+gap and a[3]+gap > b[1]


def line_hits_rect(a, b, rect):
    """Slab clipping for a finite line segment and an axis-aligned rectangle."""
    low, high = 0., 1.
    for axis in (0, 1):
        delta = b[axis]-a[axis]
        if abs(delta) < 1e-10:
            if not rect[axis] <= a[axis] <= rect[axis+2]:
                return False
        else:
            start, end = sorted(((rect[axis]-a[axis])/delta, (rect[axis+2]-a[axis])/delta))
            low, high = max(low, start), min(high, end)
            if low > high:
                return False
    return True


def segments_cross(a, b, c, d):
    def cross(p, q, r):
        return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
    return cross(a, b, c)*cross(a, b, d) < 0 and cross(c, d, a)*cross(c, d, b) < 0


def annotation_scene(state):
    points, lines, legend = [], [], []
    measurements = state.get("points", {})
    references = state.get("references", {})
    edits = {}
    for name, edit in state.get("edits", {}).items():
        if edit.get("dual_rulers"):
            for kind in ("move", "resize"):
                edits[name + "_" + kind] = {**edit, "kind": kind, "ruler": edit["dual_rulers"][kind]}
        else:
            edits[name] = edit

    def point(pixel, short, original, role, priority, color=None):
        points.append({"pixel": list(map(float, pixel)), "short": short, "original": original,
                       "role": role, "priority": priority, "color": color or COLORS[role]})

    def line(a, b, role, color=None, style="solid", arrows=0, width=2):
        lines.append({"a": list(map(float, a)), "b": list(map(float, b)), "role": role,
                      "color": color or COLORS[role], "style": style, "arrows": arrows, "width": width})

    for index, (name, value) in enumerate(measurements.items(), 1):
        point(value["pixel"], f"Q{index}", name, "measurement", 5)
    for index, (name, value) in enumerate(state.get("relations", {}).items(), 1):
        a, b = measurements[value["start"]]["pixel"], measurements[value["end"]]["pixel"]
        line(a, b, "relation", style="dashed", width=1.5)
        # Relation values belong in the legend, not across the object between two points.
        legend.append({"label": f"L{index}", "kind": "relation", "color": COLORS["relation"],
                       "original": name, "value": value["stored_scalar"],
                       "from": value["start"], "to": value["end"]})
    for index, (name, value) in enumerate(references.items(), 1):
        suffix = f".{index}" if index > 1 else ""
        line(value["R0"], value["R1"], "reference", width=3)
        for key in ("R0", "R1"):
            point(value[key], key+suffix, f"{name}:{key}", "reference", 1)
    for index, (name, edit) in enumerate(edits.items(), 1):
        index = state.get("visual_edit_ids", {}).get(name, index)
        ruler = edit["ruler"]
        suffix = f".{index}" if index > 1 else ""
        color = EDIT_COLORS[(index-1) % len(EDIT_COLORS)]
        controls = ruler["controls"]
        line(controls["A"], controls["B"], "axis", style="dashed", width=2)
        for key in ("A", "B", "P"):
            point(controls[key], key+suffix, f"{name}:{key}",
                  "anchor" if key == "P" else "axis", 0 if key == "P" else 2)
        if "M" in ruler:
            point(ruler["M"], "M"+suffix, f"{name}:M", "anchor", 3)
        a, b = ruler["target_pixels"]
        line(a, b, "target", color, arrows=1 if edit["kind"] == "move" else 2, width=3)
        for endpoint, pixel in enumerate((a, b)):
            point(pixel, f"T{endpoint}{suffix}", f"{name}:T{endpoint}", "target", 4, color)
        legend.append({"label": f"E{index}", "kind": "edit", "color": color, "original": name,
                       "object_id": edit["object_id"], "edit_kind": edit["kind"], "length": ruler["length"]})
    return points, lines, legend


def group_points(points):
    groups = []
    for point in sorted(points, key=lambda p: p["priority"]):
        group = next((g for g in groups if np.linalg.norm(np.asarray(g["pixel"])-point["pixel"]) < 1e-4), None)
        if group is None:
            group = {"pixel": point["pixel"], "aliases": []}
            groups.append(group)
        group["aliases"].append(point)
    for group in groups:
        aliases = group["aliases"]
        # Q IDs remain in the legend when an explicit geometric role names the same point.
        preferred = [a for a in aliases if a["role"] != "measurement"] or aliases
        tokens, used = [], set()
        for alias in preferred:
            if alias["short"] not in used:
                tokens.append({"text": alias["short"], "color": alias["color"]})
                used.add(alias["short"])
        if len(tokens) > 3:
            tokens = tokens[:2] + [{"text": f"+{len(tokens)-2}", "color": "#edf3f5"}]
        group["tokens"] = tokens
        group["label"] = " / ".join(t["text"] for t in tokens)
        group["color"] = aliases[0]["color"]
        group["role"] = aliases[0]["role"]
    return groups


def place_labels(groups, lines, width, height, font, scale):
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    placed, leaders = [], []
    marker_boxes = [(g["pixel"][0]-8, g["pixel"][1]-8, g["pixel"][0]+8, g["pixel"][1]+8) for g in groups]
    for group in groups:
        x, y = group["pixel"]
        tw = math.ceil(measure.textlength(group["label"], font=font)/scale)+16
        th = 28
        candidates = []
        for radius in (30, 46, 66, 92, 124, 164, 218, 280):
            for angle in (-math.pi/2, math.pi/2, 0, math.pi, -math.pi/4, math.pi/4,
                          3*math.pi/4, -3*math.pi/4, -math.pi/6, math.pi/6, -5*math.pi/6, 5*math.pi/6):
                cx, cy = x+radius*math.cos(angle), y+radius*math.sin(angle)
                left = max(3, min(cx-tw/2, width-tw-3))
                top = max(3, min(cy-th/2, height-th-3))
                candidates.append((left, top, left+tw, top+th))
        # Dense clusters may need to fan out beyond the local polar candidates.
        candidates.extend((xx, yy, xx+tw, yy+th)
                          for yy in range(3, max(4, height-th-2), 34)
                          for xx in range(3, max(4, width-tw-2), max(35, tw+6)))
        best = None
        for rect in candidates:
            if tw > width-6 or th > height-6 or any(intersects(rect, box, 5) for box in placed):
                continue
            if any(intersects(rect, box, 2) for box in marker_boxes):
                continue
            end = (max(rect[0], min(x, rect[2])), max(rect[1], min(y, rect[3])))
            distance = math.hypot(end[0]-x, end[1]-y)
            crossing = sum(segments_cross((x, y), end, a, b) for a, b in leaders)
            obstruction = sum(line_hits_rect((x, y), end, r) for r in placed)
            line_cover = sum(line_hits_rect(l["a"], l["b"], rect) for l in lines)
            line_cover += sum(line_hits_rect(a, b, rect) for a, b in leaders)
            marker_cross = sum(line_hits_rect((x, y), end, box) for box in marker_boxes
                               if not (box[0] <= x <= box[2] and box[1] <= y <= box[3]))
            score = distance + crossing*150 + obstruction*200 + line_cover*70 + marker_cross*150
            if best is None or score < best[0]:
                best = (score, rect, end)
        if best is None:
            group["label_rect"] = None
            group["leader"] = None
            continue
        _, rect, end = best
        group["label_rect"], group["leader"] = list(rect), [list(group["pixel"]), list(end)]
        placed.append(rect)
        leaders.append((group["pixel"], end))


def render_annotations(source, task, state):
    """Return same-size RGB and a complete short-label-to-control mapping."""
    width, height = source.size
    scale = 2
    image = Image.new("RGBA", (width*scale, height*scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    font_file = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    font = ImageFont.truetype(str(font_file), 16*scale) if font_file.exists() else ImageFont.load_default(size=16*scale)
    points, lines, legend = annotation_scene(state)
    visible = [p for p in points if np.isfinite(p["pixel"]).all() and
               0 <= p["pixel"][0] < width and 0 <= p["pixel"][1] < height]
    groups = group_points(visible)
    place_labels(groups, lines, width, height, font, scale)

    def coords(value):
        return tuple(float(v)*scale for v in value)

    def segment(a, b, color, stroke=2, dashed=False, shadow=True):
        import cv2
        aa, bb = [tuple(int(round(float(np.clip(v, -1e7, 1e7)))) for v in p) for p in (a, b)]
        inside, aa, bb = cv2.clipLine((0, 0, width, height), aa, bb)
        if not inside:
            return
        if dashed:
            delta = np.asarray(bb, float)-aa
            length = float(np.linalg.norm(delta))
            if length <= 0:
                return
            for offset in np.arange(0, length, 12):
                start = np.asarray(aa)+delta*(offset/length)
                end = np.asarray(aa)+delta*(min(offset+7, length)/length)
                segment(start, end, color, stroke, shadow=shadow)
        else:
            if shadow:
                draw.line([coords(aa), coords(bb)], fill="#152127", width=max(1, round((stroke+1.5)*scale)))
            draw.line([coords(aa), coords(bb)], fill=color, width=max(1, round(stroke*scale)))

    for sketch in task.get("sketches", []):
        for a, b in zip(sketch["pixels"], sketch["pixels"][1:]):
            segment(a, b, COLORS["sketch"], 1.5, dashed=True, shadow=False)
        if sketch.get("role") == "target_ruler_intent":
            a, b = np.asarray(sketch["pixels"][0]), np.asarray(sketch["pixels"][-1])
            delta = b-a
            length = float(np.linalg.norm(delta))
            if length > 1:
                direction = delta/length
                normal = np.array([-direction[1], direction[0]])
                for side in (-1, 1):
                    segment(b, b-direction*10+normal*side*5, COLORS["sketch"], 2)
            short_label = sketch["id"]
            center = (a+b)/2
            x = float(np.clip(center[0]+6, 2, max(2, width-70)))
            y = float(np.clip(center[1]-24, 2, max(2, height-24)))
            draw.rectangle([coords([x-3, y]), coords([x+55, y+22])], fill="#152127")
            draw.text(coords([x, y]), short_label, font=font, fill=COLORS["sketch"])
    for line in lines:
        segment(line["a"], line["b"], line["color"], line["width"], line["style"] == "dashed")
        a, b = np.asarray(line["a"]), np.asarray(line["b"])
        length = float(np.linalg.norm(b-a))
        if line["arrows"] and length > 1:
            direction = (b-a)/length
            normal = np.array([-direction[1], direction[0]])
            size = min(10., max(4., length*.28))
            tips = [(b, -1)] + ([(a, 1)] if line["arrows"] == 2 else [])
            for tip, sign in tips:
                for side in (-1, 1):
                    segment(tip, tip+direction*sign*size+normal*side*size*.45, line["color"], 2.5)
    for group in groups:
        if group["leader"]:
            segment(*group["leader"], group["color"], 1, shadow=True)
    for group in groups:
        x, y = group["pixel"]
        box = coords((x-4, y-4, x+4, y+4))
        if group["role"] == "reference":
            draw.polygon([coords((x, y-5)), coords((x+5, y)), coords((x, y+5)), coords((x-5, y))],
                         fill=group["color"], outline="#142027", width=2)
        elif group["role"] == "axis":
            draw.rectangle(box, fill=group["color"], outline="#142027", width=2)
        elif group["role"] == "target":
            draw.ellipse(box, fill="#142027", outline=group["color"], width=3)
        else:
            draw.ellipse(box, fill=group["color"], outline="#142027", width=2)
        if not group["label_rect"]:
            continue
        rect = group["label_rect"]
        draw.rounded_rectangle(coords(rect), radius=4*scale, fill="#142027",
                               outline=group["color"], width=scale)
        tx, ty = (rect[0]+8)*scale, (rect[1]+14)*scale
        for i, token in enumerate(group["tokens"]):
            if i:
                separator = " / "
                draw.text((tx, ty), separator, font=font, fill="#a8b5bd", anchor="lm")
                tx += draw.textlength(separator, font=font)
            draw.text((tx, ty), token["text"], font=font, fill=token["color"], anchor="lm")
            tx += draw.textlength(token["text"], font=font)
    for group in groups:
        legend.append({
            "label": group["label"], "kind": "point", "color": group["color"], "pixel": group["pixel"],
            "aliases": [{"short": a["short"], "original": a["original"], "role": a["role"]}
                        for a in group["aliases"]],
            "label_rect": group["label_rect"], "leader": group["leader"],
        })
    composited = Image.alpha_composite(source.convert("RGBA"), image.resize((width, height), Image.Resampling.LANCZOS))
    return composited.convert("RGB"), {
        "renderer": VERSION, "image_size": [width, height], "legend": legend,
        "out_of_frame": [p for p in points if p not in visible],
        "unplaced_labels": [g["label"] for g in groups if not g["label_rect"]],
    }


def focus_pixels(state, name, args):
    """Source-frame pixels affected by one call; not an inferred object mask."""
    if name == "measure_points":
        return [point["pixel"] for point in args["points"]]
    if name == "measure_relation":
        return [state["points"][args[key]]["pixel"] for key in ("start", "end")]
    if name == "set_reference":
        return [args["R0"], args["R1"]]
    if name == "preview_edit":
        ruler = state["edits"][args["id"]]["ruler"]
        pixels = list(ruler["target_pixels"])
        # For a single edit, the detailed view focuses on the anchor and destination.
        # Direction/reference support remains visible in the global view.
        if ruler.get("controls", {}).get("P"):
            pixels.append(ruler["controls"]["P"])
        return pixels
    return []


def detail_bounds(pixels, metadata, width, height):
    if not pixels:
        return None
    pixels = np.asarray(pixels, dtype=float)
    if not np.isfinite(pixels).all():
        return None
    pixels = pixels[(pixels[:, 0] >= 0) & (pixels[:, 0] < width) &
                    (pixels[:, 1] >= 0) & (pixels[:, 1] < height)]
    if not len(pixels):
        return None
    low, high = pixels.min(axis=0)-24, pixels.max(axis=0)+24
    for entry in metadata["legend"]:
        if entry["kind"] != "point" or not entry.get("label_rect"):
            continue
        if any(np.linalg.norm(pixel-entry["pixel"]) < 1e-3 for pixel in pixels):
            rect = entry["label_rect"]
            low = np.minimum(low, np.asarray(rect[:2])-10)
            high = np.maximum(high, np.asarray(rect[2:])+10)
    center = (low+high)/2
    size = np.maximum(high-low, [240, 160])
    size = np.minimum(size, [width, height])
    low = np.clip(center-size/2, [0, 0], np.asarray([width, height])-size)
    high = low+size
    # Never leave half of a neighboring label at a crop boundary.
    for _ in range(len(metadata["legend"])+1):
        previous = np.r_[low, high].copy()
        for entry in metadata["legend"]:
            rect = entry.get("label_rect")
            if rect and intersects([*low, *high], rect):
                pixel = np.asarray(entry["pixel"])
                low = np.minimum(low, np.minimum(np.asarray(rect[:2])-8, pixel-8))
                high = np.maximum(high, np.maximum(np.asarray(rect[2:])+8, pixel+8))
        low, high = np.maximum(low, [0, 0]), np.minimum(high, [width, height])
        if np.array_equal(previous, np.r_[low, high]):
            break
    size = high-low
    if np.prod(size) > .65*width*height:
        return None
    return [int(math.floor(low[0])), int(math.floor(low[1])),
            int(math.ceil(high[0])), int(math.ceil(high[1]))]
