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

图像编辑模型能理解"移动""拉出"这类指令，但一旦指令里出现数字，编辑的幅度就近乎随机。长度是三维空间中的量，而编辑模型只在二维图像平面上学习，缺乏空间智能。为此，我们提出了 RulerEdit，采用 **measure-then-edit** 方案：先把编辑需求测量为三维空间中的尺子，再让模型沿着尺子完成编辑。

![RulerEdit 按三维目标尺编辑真实照片](assets/teaser.webp)

### 主要贡献

- 我们定义了定量图像编辑任务，并提出 RulerBench 来评估编辑的三维误差。
- 我们提出 RulerEdit，在三维空间中把编辑需求构造成目标尺，再渲染为视觉提示，为二维图像编辑模型注入了三维空间智能。
- 我们表明这种空间智能可以只从 Blender 渲染数据中学到，并泛化到真实照片。

## 开源计划

- [x] 交互式工作台与构尺智能体（`workbench/`）
- [x] RulerEdit 预训练 LoRA 权重（[Hugging Face](https://huggingface.co/cjl196/RulerEdit)）
- [ ] 训练代码
- [ ] Blender 训练数据集（10,156 对）
- [ ] RulerBench 基准数据集与评测代码

## 工作台演示

![](assets/workbench-demo.gif)

## 方法

单张图像没有绝对尺度，因此目标尺的长度定义为与图中参考尺的比值。用户或智能体在可见表面上选取五个点——参考尺 `R0R1`、方向点 `A, B` 和锚点 `P`——再由单目深度提升到三维。目标尺随后渲染为两种带深度的视觉提示：**平移场景**将场景沿尺子平移后重新投影，指示部件应移动到的位置；**扫掠面**让尺子扫过场景，指示部件最终应占据的范围。我们用 10,156 对 Blender 程序化生成的数据微调 Qwen-Image-Edit-2511（rank-16 LoRA）；训练中没有任何真实图像，模型却能直接编辑真实照片。

![RulerEdit 方法总览](assets/main_fig.png)


## 工作台

工作台在浏览器中完成深度估计、手动或智能体构尺、视觉提示渲染和图像编辑。以下命令都在仓库根目录运行。

### 安装

使用 Python 3.11 或 3.12 和 Node.js 24：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r workbench/requirements.txt
npm --prefix workbench ci
npm --prefix workbench run build
```

在同一环境中安装 [MoGe-3](https://github.com/microsoft/MoGe) 及其依赖。工作台固定使用 MoGe-3 ViT-G 估计深度和相机内参，输入长边不超过 1536 像素，采用 resolution level 9、三次细化和 FP32 推理。`RULER_MOGE_MODEL` 指定权重（默认 `Ruicheng/moge-3-vitg`），`RULER_DEPTH_DEVICE` 指定设备（默认 `cpu`）。

### 智能体设置与沙箱

自动构尺需要一个支持图像输入和工具调用的视觉语言模型，通过 OpenAI 兼容接口访问。在工作台中打开 **API settings**，填入 API key、Base URL 和模型 ID；默认模型 ID 是论文使用的 `gpt-6-astra`。网页中填写的 key 只保存在后端内存中。也可以在启动服务前设置 `OPENAI_API_KEY`、`RULER_AGENT_BASE_URL` 和 `RULER_AGENT_MODEL`。

智能体在隔离沙箱中运行 Python 和 Bash，需要 Linux 用户命名空间、Bubblewrap 和 `prlimit`。在 Debian 或 Ubuntu 上：

```bash
sudo apt-get install bubblewrap util-linux python3-venv
bash workbench/scripts/setup_sandbox.sh
```

脚本会创建含 NumPy、SciPy 和 SymPy 的 `workbench/sandbox-runtime/`。如需放在别处，把目录作为参数传给脚本，并把 `RULER_AGENT_SANDBOX` 设为同一路径。沙箱进程无法联网，也拿不到 API key。

### 图像编辑服务

编辑服务在一到两张 NVIDIA GPU 上运行 BF16 的 Qwen-Image-Edit-2511 和 RulerEdit LoRA，每张卡至少需要 23,000 MiB 空闲显存。在单独的环境中安装，并使用 CUDA 版 PyTorch：

```bash
python -m venv workbench/.venv
workbench/.venv/bin/pip install -r workbench/requirements-edit.txt
```

然后在第一个环境中启动编辑服务和工作台：

```bash
export RULER_LORA_MODEL=cjl196/RulerEdit   # 或包含 pytorch_lora_weights.safetensors 的本地目录
export RULER_EDIT_TOKEN="$(openssl rand -hex 32)"
export RULER_EDIT_GPU=0                     # 两张卡时改为 RULER_EDIT_GPUS=0,1
workbench/.venv/bin/python workbench/edit_worker.py --runtime workbench/runtime/edit &
python workbench/server.py
```

不启动编辑服务时，单独运行 `python workbench/server.py` 仍可构尺和预览模型输入。`RULER_EDIT_MODEL` 可指定基础模型的本地副本。

### 使用

打开 `http://127.0.0.1:5541`。

1. 上传图片，等待深度估计完成。
2. 描述编辑需求。涉及物理长度时，写明图中某个可见参照物的已知长度；相对需求可以直接比较场景中的物体。
3. 让智能体构尺，或者自己放置五个点。智能体的每一步都显示在面板中，可以拖动任意一点修正结果。
4. 检查蓝色定位点、编辑指令和视觉提示，然后生成编辑后的图像。

项目、上传文件、输出和智能体记录保存在 `workbench/runtime/`。自动构尺会把图像、需求和工具结果发送给所配置的模型服务。工作台没有用户账号，供本地使用；工作台和编辑服务都应只监听 `127.0.0.1`。

## 许可证

本仓库采用 [MIT 许可证](LICENSE)。

## 致谢

本项目基于 [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)、[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) 和 [MoGe-3](https://github.com/microsoft/MoGe) 构建，感谢各位作者公开模型与代码。

## 引用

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
