<p align="center"><img src="assets/ruleredit-banner.svg" alt="RulerEdit: Quantitative Image Editing via 3D Rulers" width="820"></p>

<p align="center">
<a href="https://arxiv.org/abs/2612.06292"><img src="https://img.shields.io/badge/arXiv-Paper-b31b1b.svg" alt="arXiv"></a>
<a href="https://cjl196.github.io/RulerEdit-page/"><img src="https://img.shields.io/badge/Project-Page-2878B5.svg" alt="Project Page"></a>
<a href="https://huggingface.co/cjl196/RulerEdit"><img src="https://img.shields.io/badge/Hugging%20Face-Model-FFD21E.svg" alt="Hugging Face"></a>
<a href="https://github.com/CJL196/RulerEdit"><img src="https://img.shields.io/badge/GitHub-Code-181717.svg" alt="GitHub"></a>
</p>

<h3 align="center">
<a href="https://github.com/CJL196">Jinglin Chen</a>, <a href="https://github.com/shiyi-zh0408">Shiyi Zhang</a>, Zetong Zhao, <a href="https://msssl.github.io/">Shilin Ma</a>, <a href="https://andytang15.github.io/">Yansong Tang</a> $^†$
</h3>
<h4 align="center">Tsinghua University</h4>

<p align="center"><a href="README.md">English</a> | <a href="README_zh.md">简体中文</a></p>

Image editing models follow instructions such as "move" or "pull out," but once the instruction contains a number, the magnitude of the edit is nearly random. Such a length is a quantity in 3D, whereas editing models learn only on the 2D image plane and lack spatial intelligence. We propose RulerEdit with a **measure-then-edit** paradigm: it first measures the request as a ruler in 3D and then lets the model follow it.

![RulerEdit edits real photographs according to 3D rulers](assets/teaser.webp)

### Contributions

- We define quantitative image editing and build RulerBench to evaluate the 3D error of edits.
- We propose RulerEdit, which constructs the editing request as a 3D target ruler and renders it into visual cues, bringing spatial intelligence to 2D image editing models.
- We show that this spatial intelligence can be learned solely from Blender renderings and generalizes to real photographs.

## Release Plan

- [x] Interactive workbench and ruler-construction agent (`workbench/`)
- [x] Pretrained RulerEdit LoRA weights ([Hugging Face](https://huggingface.co/cjl196/RulerEdit))
- [ ] Training code
- [ ] Blender training dataset (10,156 pairs)
- [ ] RulerBench dataset and evaluation code

## Workbench Demo

![](assets/workbench-demo.gif)

## Method

A single image has no absolute scale, so the ruler length is defined as a ratio to a reference ruler in the same image. A user or an agent picks five points on visible surfaces—reference ruler `R0R1`, direction `A, B`, and anchor `P`—and monocular depth lifts them to 3D. The target ruler is rendered into two depth-aware visual cues: a **shifted scene** that moves the scene along the ruler to show where the part should go, and a **swept surface** that sweeps the ruler across the scene to show the final extent. We fine-tune Qwen-Image-Edit-2511 (rank-16 LoRA) on 10,156 procedurally generated Blender pairs; trained without any real image, the model directly edits real photographs.

![Overview of RulerEdit](assets/main_fig.png)


## Workbench

The workbench runs depth estimation, manual or agent ruler construction, visual cue rendering and image editing in the browser. Run the commands below from the repository root.

### Install

Use Python 3.11 or 3.12 and Node.js 24:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r workbench/requirements.txt
npm --prefix workbench ci
npm --prefix workbench run build
```

Install [MoGe-3](https://github.com/microsoft/MoGe) and its dependencies in the same environment. The workbench uses MoGe-3 ViT-G for depth and camera intrinsics, with a maximum input edge of 1536 pixels, resolution level 9 and three refinement steps in FP32. `RULER_MOGE_MODEL` selects the weights (default `Ruicheng/moge-3-vitg`), and `RULER_DEPTH_DEVICE` selects the device (default `cpu`).

### Agent settings and sandbox

Automatic ruler construction needs a vision-language model with image input and tool calling through an OpenAI-compatible API. Open **API settings** in the workbench and enter the API key, Base URL and model ID; the default model ID is `gpt-6-astra`, the model used in the paper. Keys entered in the page stay in the backend's memory. You can also set `OPENAI_API_KEY`, `RULER_AGENT_BASE_URL` and `RULER_AGENT_MODEL` before starting the server.

The agent runs Python and Bash in an isolated sandbox, which needs Linux user namespaces, Bubblewrap and `prlimit`. On Debian or Ubuntu:

```bash
sudo apt-get install bubblewrap util-linux python3-venv
bash workbench/scripts/setup_sandbox.sh
```

This creates `workbench/sandbox-runtime/` with NumPy, SciPy and SymPy. To place it elsewhere, pass the directory to the script and set `RULER_AGENT_SANDBOX` to the same path. Sandbox processes have no network access and do not receive the API key.

### Image-editing worker

The worker runs BF16 Qwen-Image-Edit-2511 with the RulerEdit LoRA on one or two NVIDIA GPUs, each with at least 23,000 MiB free. Install it in a separate environment with a CUDA build of PyTorch:

```bash
python -m venv workbench/.venv
workbench/.venv/bin/pip install -r workbench/requirements-edit.txt
```

Then start the worker and the workbench from the first environment:

```bash
export RULER_LORA_MODEL=cjl196/RulerEdit   # or a local directory with pytorch_lora_weights.safetensors
export RULER_EDIT_TOKEN="$(openssl rand -hex 32)"
export RULER_EDIT_GPU=0                     # or RULER_EDIT_GPUS=0,1 for two GPUs
workbench/.venv/bin/python workbench/edit_worker.py --runtime workbench/runtime/edit &
python workbench/server.py
```

Without the worker, `python workbench/server.py` alone still supports ruler construction and previewing the model inputs. `RULER_EDIT_MODEL` selects a local copy of the base model.

### Use

Open `http://127.0.0.1:5541`.

1. Upload an image and wait for depth estimation.
2. Describe the edit. For a physical length, include the known length of a visible reference; a relative request can compare scene features directly.
3. Let the agent build the ruler, or place the five points yourself. The agent's steps appear in the panel, and you can drag any point to refine its result.
4. Check the blue locator dot, the edit instruction and the visual cues, then generate the edited image.

Projects, uploads, outputs and agent traces are stored under `workbench/runtime/`. Automatic ruler construction sends the image, the request and tool results to the configured model provider. The workbench has no user accounts and is meant for local use; keep it and the worker on `127.0.0.1`.

## License

This repository is released under the [MIT License](LICENSE).

## Acknowledgements

This project builds on [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit-2511), [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), and [MoGe-3](https://github.com/microsoft/MoGe). We thank the authors for making their models and code publicly available.

## Citation

```bibtex
@misc{chen2026ruleredit,
  title         = {{RulerEdit}: Quantitative Image Editing via {3D} Rulers},
  author        = {Chen, Jinglin and Zhang, Shiyi and Zhao, Zetong and Ma, Shilin and Tang, Yansong},
  year          = {2026},
  eprint        = {2612.06292},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.06292}
}
```
