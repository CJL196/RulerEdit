"""Public projections of editing metadata."""

INFERENCE_FIELDS = {
    "model", "lora", "lora_sha256", "dtype", "quantization", "inference_steps",
    "true_cfg_scale", "seed", "preprocessing", "input_roles", "role_ids",
    "position_encoding_version", "negative_prompt", "input_sha256", "prompt_sha256",
    "gt_used_as_condition", "model_canvas", "output_coordinate_size", "output_sha256",
}
REQUEST_FIELDS = {
    "schema", "control_contract", "frame", "kind", "sampling_policy", "editable_controls",
    "prompt_components", "prompt_model_en", "prompt_template", "prompt_language", "instruction",
    "model_canvas", "rendering", "input_images", "input_roles", "input_sha256", "gt_used",
    "ruler", "rulers", "source_coordinate_size", "coupling", "companion",
}
HEALTH_FIELDS = {"status", "model", "lora_sha256", "worker_alive", "message", "error",
                 "physical_gpu", "physical_gpus"}
STATUS_FIELDS = INFERENCE_FIELDS | {"physical_gpu", "physical_gpus", "wall_seconds", "peak_reserved_mib"}


def project_fields(value, fields):
    return {key: ("RulerEdit" if key == "lora" else item)
            for key, item in value.items() if key in fields}


def public_edit(value):
    if isinstance(value, dict):
        return {
            key: project_fields(item, STATUS_FIELDS) if key == "inference" and isinstance(item, dict)
            else public_edit(item)
            for key, item in value.items()
            if not key.lower().startswith("checkpoint")
            and key not in {"profile", "edit_profile", "physical_gpu", "physical_gpus",
                            "gpu_uuid", "gpu_uuids"}
        }
    if isinstance(value, list):
        return [public_edit(item) for item in value]
    return value
