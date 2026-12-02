"""Exact RulerEdit training prefix; preserve the native Qwen system template."""

PREFIX_ZH = (
    "原图的蓝点标出待编辑对象。MOVE参考图展示原图中各个有效像素按指定三维位移移动后的参考位置，"
    "RESIZE参考图绘制了黄色标尺作为指示，彩色扫掠面展示该标尺在场景中扫过留下的空间参考。"
    "请你遵循用户提供的指令，只修改用户描述要修改的内容，未要求改变的内容保持不变。"
    "输出不保留蓝点、标尺或扫掠标记。\n用户提示词如下：\n"
)
PREFIX_EN = (
    "The blue dot in the original image marks the object to be edited. "
    "The MOVE reference image shows the reference positions of all valid pixels from the original image "
    "after the specified 3D translation. The RESIZE reference image provides a yellow ruler as a guide, "
    "and the colored swept surfaces provide spatial references left by sweeping this ruler through the scene. "
    "Follow the user's instructions: change only what the user asks to change, and keep everything else unchanged. "
    "Do not retain the blue dot, ruler, or sweep markings in the output.\n"
    "The user's instruction is as follows:\n"
)
PROTOCOL = "unified_reference_bilingual_v1"

def english_instruction(state):
    """Resolve legacy bound translations, without translating or changing text."""
    instruction = state["prompt"].strip()
    translated = state.get("prompt_en", "").strip()
    if translated and state.get("prompt_en_source") == instruction:
        return translated
    return instruction
