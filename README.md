<div align="center">

<h1>🎨 Image Generation with Pre-trained Models</h1>

<p>
  <b>Task-02 | Generative AI Series</b><br/>
  Utilize pre-trained generative models like <b>DALL-E-mini</b> and <b>Stable Diffusion</b> to create stunning images from text prompts.
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/🤗 Diffusers-0.21%2B-yellow?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Gradio-4.0%2B-FF7C00?style=for-the-badge&logo=gradio&logoColor=white"/>
  <img src="https://img.shields.io/badge/OpenAI-DALL--E 3-412991?style=for-the-badge&logo=openai&logoColor=white"/>
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

</div>

---

## 📌 Overview

This project demonstrates how to leverage **state-of-the-art pre-trained generative AI models** to create images from text descriptions (text-to-image generation). It covers three major models/APIs across a Jupyter notebook, a full Gradio web app, and an interactive HTML demo.

| Model | Provider | Cost | Quality |
|-------|----------|------|---------|
| **Stable Diffusion 2.1** | Hugging Face (Local) | 🆓 Free | ⭐⭐⭐⭐ |
| **DALL-E mini (Craiyon)** | Craiyon API | 🆓 Free | ⭐⭐ |
| **DALL-E 3** | OpenAI API | 💰 ~$0.04/img | ⭐⭐⭐⭐⭐ |

---

## 🧠 How It Works

```
Text Prompt ──→ [ CLIP Text Encoder ] ──→ Embedding Vector
                                                │
Random Noise ──→ [ U-Net Denoiser (N steps) ] ─┘──→ Clean Latent
                                                │
                                    [ VAE Decoder ] ──→ 🖼️ Final Image
```

> **Stable Diffusion** uses Latent Diffusion — compressing images into a smaller latent space before diffusion, making it fast and memory-efficient.

---

## 📂 Project Structure

```
Task-2/
│
├── 📓 image_generation_pretrained_models.ipynb   ← Main notebook (8 sections)
├── 🌐 app.py                                     ← Gradio interactive web app
├── 🖥️ demo_ui.html                               ← Static HTML visual demo
├── 📋 requirements.txt                           ← Python dependencies
├── 📖 README.md                                  ← This file
│
└── 📁 generated_images/                          ← Auto-created on run
    ├── sd_basic.png
    ├── sd_negative_prompt_comparison.png
    ├── sd_cfg_sweep.png
    ├── sd_steps_sweep.png
    ├── sd_gallery.png
    ├── dalle_mini_results.png
    ├── dalle3_comparison.png
    ├── img2img_transformations.png
    └── style_transfer_gallery.png
```

---

## 🚀 Quick Start

### 1. Create a Virtual Environment

```bash
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (macOS/Linux)
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3A. Launch Jupyter Notebook

```bash
jupyter notebook image_generation_pretrained_models.ipynb
```

### 3B. Launch Gradio Web App 🌐

```bash
python app.py
# Open: http://127.0.0.1:7860
```

### 3C. Open HTML Demo (no install needed)

```bash
# Just double-click demo_ui.html in your file explorer
# Or open it in any browser — no server required!
```

> 💡 **Tip**: For Stable Diffusion, a GPU with **6+ GB VRAM** is recommended. The notebook works on CPU too but will be slower. Use **Google Colab** (free GPU) for best results.

---

## 📖 Notebook Sections

| # | Section | Description |
|---|---------|-------------|
| 1 | ⚙️ **Environment Setup** | Install all required packages |
| 2 | 📦 **Imports & Config** | GPU detection, directory setup |
| 3 | 🌌 **Stable Diffusion 2.1** | Local text-to-image generation |
| 3.1 | Basic Generation | First image from prompt |
| 3.2 | Negative Prompts | Improve quality by excluding unwanted elements |
| 3.3 | CFG Scale Sweep | Explore guidance scale (1–20) effects |
| 3.4 | Inference Steps | Quality vs. speed tradeoff analysis |
| 3.5 | Batch Gallery | 6 diverse prompts in one grid |
| 4 | 🤖 **DALL-E mini** | Free Craiyon API generation |
| 5 | 🔑 **DALL-E 3** | OpenAI API premium generation |
| 6 | 🖼️ **Image-to-Image** | Transform images with SD img2img |
| 7 | ✨ **Style Transfer** | Photorealistic, Oil Paint, Anime, Cyberpunk & more |
| 8 | 📊 **Model Comparison** | Side-by-side analysis table |

---

## 🌐 Gradio Web App Features (`app.py`)

| Tab | Feature |
|-----|---------|
| 🌌 **Text-to-Image** | Full SD 2.1 generation with all parameters + 6 prompt templates |
| 🤖 **DALL-E mini** | One-click Craiyon API generation |
| 🖼️ **Image-to-Image** | Upload any image → transform with a new prompt |
| 🎭 **Style Gallery** | Multi-select styles applied to one subject |
| 📚 **About & Guide** | Parameter reference and prompt tips |

---

## 🔬 Key Experiments & Results

### 🎛️ Guidance Scale (CFG) Effect
Controls how strictly the model follows the text prompt:
- **CFG 2** → Creative, loose interpretation
- **CFG 7.5** → Balanced (recommended)
- **CFG 20** → Strict but may look unnatural

### ⏱️ Inference Steps vs Quality
| Steps | Time (GPU) | Quality |
|-------|-----------|---------|
| 5  | ~1s  | Rough, noisy |
| 10 | ~2s  | Recognizable |
| 20 | ~4s  | Good ✅ |
| 30 | ~6s  | Better |
| 50 | ~10s | Best quality |

### 🎭 Supported Art Styles
`Photorealistic` · `Oil Painting` · `Watercolor` · `Anime` · `Pencil Sketch` · `Cyberpunk` · `Impressionism` · `Low-Poly`

---

## 🛠️ Technologies Used

| Technology | Purpose |
|-----------|---------|
| **Python 3.10+** | Core programming language |
| **PyTorch 2.0+** | Deep learning backend |
| **Hugging Face Diffusers** | Stable Diffusion pipeline |
| **Hugging Face Transformers** | CLIP text encoder |
| **Gradio 4.0+** | Interactive web UI |
| **OpenAI Python SDK** | DALL-E 3 API access |
| **Pillow (PIL)** | Image processing & saving |
| **Matplotlib** | Visualization & image grids |
| **NumPy / Pandas** | Data processing & comparison tables |

---

## 📚 References

| # | Resource |
|---|---------|
| [#1](https://arxiv.org/abs/2112.10752) | Rombach et al. — *High-Resolution Image Synthesis with Latent Diffusion Models* (Stable Diffusion Paper) |
| [#2](https://huggingface.co/dalle-mini/dalle-mini) | DALL-E mini on Hugging Face |
| [#3](https://huggingface.co/docs/diffusers/index) | Hugging Face Diffusers Library Documentation |
| [#4](https://platform.openai.com/docs/guides/images) | OpenAI DALL-E 3 API Documentation |

---

## ☁️ Run on Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

> Click the badge above → Upload the `.ipynb` file → Enable GPU (`Runtime > Change runtime type > GPU`) → Run all cells!

---

## 🔑 OpenAI API Key (Optional)

DALL-E 3 section requires an API key. Set it safely:

```python
import os
os.environ["OPENAI_API_KEY"] = "sk-your-key-here"
```

Or use a `.env` file (never commit your key to GitHub!):
```bash
# .env
OPENAI_API_KEY=sk-your-key-here
```

---

## 💡 Tips for Best Results

1. **Be descriptive** — "A futuristic city at sunset, cinematic, 4K, neon lights" > "a city"
2. **Use negative prompts** — Always add: `"blurry, ugly, low quality, watermark"`
3. **CFG Scale 7-9** — Sweet spot for most prompts
4. **20-25 steps** — Optimal speed/quality with DPM-Solver++
5. **Use GPU on Colab** — 10x faster than CPU
6. **Fix the seed** — Same seed = reproducible result across runs

---

## 📄 License

This project is licensed under the **MIT License** — feel free to use, modify, and share!

---

<div align="center">
  <b>⭐ Star this repo if you found it helpful!</b><br/>
  Made with ❤️ as part of the <b>Generative AI Learning Series</b>
</div>
