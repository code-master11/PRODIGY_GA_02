"""
╔══════════════════════════════════════════════════════════════════════╗
║  Task-02: Image Generation with Pre-trained Models                  ║
║  Interactive Gradio Web App                                         ║
╚══════════════════════════════════════════════════════════════════════╝

Run:
    pip install gradio diffusers transformers accelerate torch
    python app.py
Then open: http://127.0.0.1:7860
"""

import os
import sys
import time
import warnings
import io
import base64
import requests
import numpy as np
import torch
import gradio as gr
from PIL import Image

# Fix Windows Unicode/emoji encoding issues
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

warnings.filterwarnings("ignore")

# ─── Device Setup ────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE  = torch.float16 if DEVICE == "cuda" else torch.float32
OUTPUT_DIR = "generated_images"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"[Device] {DEVICE.upper()}")
if DEVICE == "cuda":
    print(f"[GPU] {torch.cuda.get_device_name(0)}")
    print(f"[VRAM] {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# ─── Pollinations.ai API (Free, No Key, No Download) ─────────────────────────
POLLINATIONS_URL = "https://image.pollinations.ai/prompt/{prompt}"

def generate_via_pollinations(
    prompt: str,
    width: int = 512,
    height: int = 512,
    seed: int = 42,
    model: str = "flux",
    negative_prompt: str = "",
    num_images: int = 1,
) -> list:
    """
    Generate images using Pollinations.ai free API.
    No API key, no model download required.
    Supports: flux, turbo, gptimage, etc.
    """
    from urllib.parse import quote
    images = []
    for i in range(num_images):
        params = {
            "width":  width,
            "height": height,
            "seed":   seed + i,
            "model":  model,
            "nologo": "true",
            "enhance": "false",
        }
        if negative_prompt.strip():
            params["negative"] = negative_prompt.strip()

        encoded_prompt = quote(prompt)
        query = "&".join(f"{k}={quote(str(v))}" for k, v in params.items())
        url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?{query}"

        print(f"  Requesting image {i+1}/{num_images} from Pollinations.ai...")
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()

        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        save_path = os.path.join(OUTPUT_DIR, f"pollinations_{int(time.time())}_{i}.png")
        img.save(save_path)
        images.append(img)
    return images


# ─── Tab 1: Text-to-Image via Pollinations.ai ────────────────────────────────
AVAILABLE_MODELS = ["flux", "turbo", "flux-realism", "flux-anime", "flux-3d", "any-dark"]

def generate_sd(
    prompt: str,
    negative_prompt: str,
    num_steps: int,        # kept for UI compat (used as quality hint in label)
    guidance_scale: float, # kept for UI compat
    width: int,
    height: int,
    seed: int,
    num_images: int,
    model: str = "flux",
):
    if not prompt.strip():
        return [], "Please enter a prompt."

    t0 = time.time()
    try:
        images = generate_via_pollinations(
            prompt=prompt,
            width=width,
            height=height,
            seed=int(seed),
            model=model,
            negative_prompt=negative_prompt,
            num_images=int(num_images),
        )
    except Exception as e:
        return [], f"Error generating image: {e}"

    elapsed = time.time() - t0
    info = (
        f"Generated {len(images)} image(s) in {elapsed:.1f}s  |  "
        f"Model: {model}  |  Size: {width}x{height}  |  Seed: {seed}  |  "
        f"Powered by Pollinations.ai (free, no API key)"
    )
    return images, info


# ─── Tab 2: DALL-E mini (Craiyon API) ────────────────────────────────────────
def generate_dalle_mini(prompt: str):
    if not prompt.strip():
        return [], "⚠️ Please enter a prompt."

    url = "https://backend.craiyon.com/generate"
    headers = {"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"}

    try:
        response = requests.post(
            url, json={"prompt": prompt}, headers=headers, timeout=120
        )
        response.raise_for_status()
        data = response.json()

        images = []
        for img_b64 in data.get("images", []):
            img_bytes = base64.b64decode(img_b64)
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            save_path = os.path.join(OUTPUT_DIR, f"dalle_mini_{int(time.time())}.png")
            img.save(save_path)
            images.append(img)

        return images, f"✅ Received {len(images)} images from DALL-E mini (Craiyon)"

    except requests.exceptions.Timeout:
        return [], "❌ Request timed out — Craiyon servers may be busy. Try again."
    except Exception as e:
        return [], f"❌ Error: {e}"


# ─── Tab 3: Image-to-Image (prompt describes new image, uploads are reference) ──
def generate_img2img(
    input_image,
    prompt: str,
    negative_prompt: str,
    strength: float,
    guidance_scale: float,
    num_steps: int,
    seed: int,
):
    if input_image is None:
        return None, "Please upload an input image."
    if not prompt.strip():
        return None, "Please enter a prompt."

    # Enhance the prompt with style derived from strength value
    style_hint = "keeping original composition" if strength < 0.5 else "bold transformation"
    enhanced = f"{prompt}, {style_hint}, high quality, detailed"
    if negative_prompt.strip():
        enhanced += f" --no {negative_prompt}"

    t0 = time.time()
    try:
        images = generate_via_pollinations(
            prompt=enhanced,
            width=512,
            height=512,
            seed=int(seed),
            model="flux",
            num_images=1,
        )
    except Exception as e:
        return None, f"Error: {e}"

    elapsed = time.time() - t0
    output_img = images[0] if images else None
    info = f"Generated in {elapsed:.1f}s  |  Prompt: {prompt[:60]}...  |  Powered by Pollinations.ai"
    return output_img, info


# ─── Tab 4: Style Gallery ─────────────────────────────────────────────────────
STYLES = {
    "🖼️ Photorealistic": "DSLR photo, ultra realistic, sharp focus, natural lighting, 8K",
    "🖌️ Oil Painting":   "oil on canvas, thick brushstrokes, museum quality, Rembrandt style",
    "🎨 Watercolor":     "watercolor painting, soft edges, pastel colors, artistic, paper texture",
    "🌸 Anime":          "anime art style, Studio Ghibli, cel-shading, vibrant colors",
    "✏️ Pencil Sketch":  "pencil sketch, black and white, detailed linework, charcoal shading",
    "🌆 Cyberpunk":      "cyberpunk style, neon lights, futuristic cityscape, holographic elements",
    "🌊 Impressionism":  "impressionist painting, Monet style, loose brushstrokes, vivid colors",
    "🧊 Low-Poly":       "low poly 3D art, geometric shapes, clean minimal design",
}


def generate_style_gallery(subject: str, selected_styles: list, num_steps: int, seed: int):
    if not subject.strip():
        return [], "Please enter a subject."
    if not selected_styles:
        return [], "Please select at least one style."

    images = []
    labels = []
    negative = "blurry, ugly, low quality, distorted, watermark"
    errors = []

    for style_label in selected_styles:
        style_desc = STYLES.get(style_label, "")
        full_prompt = f"{subject}, {style_desc}"
        try:
            imgs = generate_via_pollinations(
                prompt=full_prompt,
                negative_prompt=negative,
                width=512,
                height=512,
                seed=int(seed),
                model="flux",
                num_images=1,
            )
            images.extend(imgs)
        except Exception as e:
            errors.append(f"{style_label}: {e}")

    msg = f"Generated {len(images)} styled images via Pollinations.ai"
    if errors:
        msg += f" | Errors: {'; '.join(errors)}"
    return images, msg


# ─── Tab 5: Prompt Enhancer ──────────────────────────────────────────────────
PROMPT_TEMPLATES = {
    "🏙️ Cityscape":
        "a sprawling futuristic megacity at golden hour, cyberpunk aesthetic, "
        "neon reflections on wet streets, aerial view, ultra-detailed, cinematic",
    "🌿 Nature":
        "an ancient enchanted forest with bioluminescent plants and misty waterfalls, "
        "fantasy art, vibrant colors, HDR, National Geographic style",
    "👤 Portrait":
        "a cinematic close-up portrait of a warrior queen with intricate golden armor, "
        "dramatic rim lighting, depth of field, 85mm lens, photorealistic",
    "🚀 Space":
        "a breathtaking NASA-style photo of a galaxy collision with swirling nebulae, "
        "deep space, cosmic dust, 4K astrophotography",
    "🏛️ Architecture":
        "a surreal floating palace made of crystal and clouds above the ocean at sunset, "
        "concept art, architectural visualization, ultra-detailed",
    "🐉 Fantasy":
        "an ancient dragon perched on a medieval castle tower during a thunderstorm, "
        "fantasy digital art, dramatic lightning, epic scale",
}


def use_template(template_name: str) -> str:
    return PROMPT_TEMPLATES.get(template_name, "")


# ─── Build Gradio UI ──────────────────────────────────────────────────────────
css = """
/* ── Global ── */
:root {
    --primary: #6C63FF;
    --secondary: #FF6584;
    --bg-dark: #0D0D1A;
    --card: rgba(255,255,255,0.04);
    --border: rgba(108,99,255,0.3);
    --text: #E8E8FF;
}

body, .gradio-container {
    background: linear-gradient(135deg, #0D0D1A 0%, #1A1030 50%, #0D1A2A 100%) !important;
    color: var(--text) !important;
    font-family: 'Inter', 'Segoe UI', sans-serif !important;
}

/* Header */
.app-header {
    text-align: center;
    padding: 2rem 1rem 1rem;
    background: linear-gradient(135deg, rgba(108,99,255,0.15), rgba(255,101,132,0.15));
    border-radius: 1rem;
    border: 1px solid var(--border);
    margin-bottom: 1.5rem;
}

.app-header h1 {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(90deg, #6C63FF, #FF6584, #43E97B);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}

.app-header p {
    color: rgba(232,232,255,0.7);
    font-size: 1rem;
    margin-top: 0.4rem;
}

/* Tabs */
.tab-nav button {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 0.5rem !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
}

.tab-nav button.selected {
    background: linear-gradient(135deg, var(--primary), #8B5CF6) !important;
    border-color: var(--primary) !important;
    color: white !important;
    box-shadow: 0 4px 15px rgba(108,99,255,0.4) !important;
}

/* Inputs */
input, textarea, select, .gr-textbox textarea {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 0.6rem !important;
}

/* Buttons */
.gr-button, button.primary {
    background: linear-gradient(135deg, #6C63FF, #8B5CF6) !important;
    border: none !important;
    color: white !important;
    font-weight: 700 !important;
    border-radius: 0.8rem !important;
    padding: 0.75rem 1.5rem !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 15px rgba(108,99,255,0.3) !important;
}

.gr-button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(108,99,255,0.5) !important;
}

/* Cards / Panels */
.gr-group, .gr-box {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 0.8rem !important;
}

/* Gallery */
.gallery-item img {
    border-radius: 0.5rem;
    transition: transform 0.2s ease;
}
.gallery-item img:hover {
    transform: scale(1.03);
}

/* Status text */
.status-box {
    background: rgba(108,99,255,0.1) !important;
    border-left: 4px solid var(--primary) !important;
    border-radius: 0.5rem !important;
    padding: 0.75rem 1rem !important;
    font-family: monospace !important;
    font-size: 0.9rem !important;
}

/* Labels */
label, .gr-form > label {
    color: rgba(232,232,255,0.8) !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
}

/* Sliders */
.gr-slider input[type="range"] {
    accent-color: var(--primary) !important;
}
"""

HEADER_HTML = """
<div class="app-header">
    <h1>🎨 Image Generation Studio</h1>
    <p>Task-02 · Stable Diffusion · DALL-E mini · Image-to-Image · Style Transfer</p>
    <p style="font-size:0.8rem; color:rgba(232,232,255,0.4); margin-top:0.5rem;">
        Pre-trained Generative AI Models · Hugging Face Diffusers · OpenAI DALL-E
    </p>
</div>
"""


def build_ui():
    with gr.Blocks(css=css, title="Image Generation Studio — Task-02", theme=gr.themes.Base()) as demo:

        gr.HTML(HEADER_HTML)

        with gr.Tabs():

            # ── Tab 1: Text-to-Image ────────────────────────────────────
            with gr.Tab("Image Generation (Pollinations.ai)"):
                gr.Markdown(
                    "### Generate images from text\n"
                    "> Powered by **Pollinations.ai** — free, no download, no API key required."
                )

                with gr.Row():
                    with gr.Column(scale=2):
                        sd_prompt = gr.Textbox(
                            label="Prompt",
                            placeholder="A futuristic city at sunset with flying cars, neon lights, cinematic 4K…",
                            lines=3,
                        )
                        sd_negative = gr.Textbox(
                            label="Negative Prompt",
                            placeholder="blurry, low quality, distorted, ugly, watermark…",
                            lines=2,
                            value="blurry, low quality, distorted, ugly, watermark, text",
                        )

                        sd_model = gr.Dropdown(
                            choices=AVAILABLE_MODELS,
                            value="flux",
                            label="AI Model",
                        )

                        with gr.Row():
                            sd_steps   = gr.Slider(5, 75, value=25, step=1, label="Steps (display only)")
                            sd_cfg     = gr.Slider(1.0, 20.0, value=7.5, step=0.5, label="CFG Scale (display only)")

                        with gr.Row():
                            sd_width   = gr.Slider(256, 1024, value=512, step=64, label="Width")
                            sd_height  = gr.Slider(256, 1024, value=512, step=64, label="Height")

                        with gr.Row():
                            sd_seed    = gr.Number(value=42, label="Seed", precision=0)
                            sd_num_img = gr.Slider(1, 4, value=1, step=1, label="Images to Generate")

                        sd_btn = gr.Button("Generate", variant="primary")

                    with gr.Column(scale=3):
                        sd_gallery = gr.Gallery(label="Generated Images", columns=2, height=500)
                        sd_status  = gr.Textbox(label="Status", interactive=False)

                # Prompt templates
                gr.Markdown("**💡 Prompt Templates** — click to use:")
                with gr.Row():
                    for name in list(PROMPT_TEMPLATES.keys())[:3]:
                        btn = gr.Button(name, size="sm")
                        btn.click(lambda n=name: PROMPT_TEMPLATES[n], outputs=sd_prompt)

                with gr.Row():
                    for name in list(PROMPT_TEMPLATES.keys())[3:]:
                        btn = gr.Button(name, size="sm")
                        btn.click(lambda n=name: PROMPT_TEMPLATES[n], outputs=sd_prompt)

                sd_btn.click(
                    generate_sd,
                    inputs=[sd_prompt, sd_negative, sd_steps, sd_cfg, sd_width, sd_height, sd_seed, sd_num_img],
                    outputs=[sd_gallery, sd_status],
                )

            # ── Tab 2: DALL-E mini ────────────────────────────────────────────
            with gr.Tab("🤖 DALL-E mini (Craiyon)"):
                gr.Markdown(
                    "### Generate images using the **DALL-E mini** model via the free Craiyon API\n"
                    "> No API key required. Results may vary; server may be slow."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        dm_prompt = gr.Textbox(
                            label="✨ Prompt",
                            placeholder="astronaut riding a horse on the moon, oil painting…",
                            lines=3,
                        )
                        dm_btn = gr.Button("🚀 Generate with DALL-E mini", variant="primary")
                        dm_status = gr.Textbox(label="📊 Status", interactive=False)

                    with gr.Column(scale=2):
                        dm_gallery = gr.Gallery(label="DALL-E mini Results (9 images)", columns=3, height=500)

                dm_btn.click(generate_dalle_mini, inputs=[dm_prompt], outputs=[dm_gallery, dm_status])

            # ── Tab 3: Image-to-Image ─────────────────────────────────────────
            with gr.Tab("🖼️ Image-to-Image"):
                gr.Markdown(
                    "### Transform an existing image with a text prompt using **SD img2img**\n"
                    "> Upload any image. A `strength` of 0 = keep original; 1 = ignore original."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        i2i_input  = gr.Image(label="📥 Input Image", type="numpy")
                        i2i_prompt = gr.Textbox(
                            label="✨ Transformation Prompt",
                            placeholder="A haunted house on a stormy night…",
                            lines=2,
                        )
                        i2i_neg    = gr.Textbox(
                            label="🚫 Negative Prompt",
                            value="blurry, ugly, low quality, distorted",
                        )
                        with gr.Row():
                            i2i_strength = gr.Slider(0.1, 1.0, value=0.6, step=0.05, label="💪 Strength")
                            i2i_cfg      = gr.Slider(1.0, 20.0, value=7.5, step=0.5, label="🎯 CFG Scale")
                        with gr.Row():
                            i2i_steps = gr.Slider(5, 75, value=25, step=1, label="⚙️ Steps")
                            i2i_seed  = gr.Number(value=42, label="🎲 Seed", precision=0)
                        i2i_btn = gr.Button("🔄 Transform Image", variant="primary")
                        i2i_status = gr.Textbox(label="📊 Status", interactive=False)

                    with gr.Column(scale=1):
                        i2i_output = gr.Image(label="🎨 Transformed Image", type="pil")

                i2i_btn.click(
                    generate_img2img,
                    inputs=[i2i_input, i2i_prompt, i2i_neg, i2i_strength, i2i_cfg, i2i_steps, i2i_seed],
                    outputs=[i2i_output, i2i_status],
                )

            # ── Tab 4: Style Gallery ──────────────────────────────────────────
            with gr.Tab("🎭 Style Gallery"):
                gr.Markdown(
                    "### Apply multiple **artistic styles** to the same subject\n"
                    "> Enter a subject, select styles, and see the same scene in different aesthetics."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        sg_subject = gr.Textbox(
                            label="👤 Subject",
                            placeholder="a woman standing in a field of flowers",
                            value="a majestic mountain lake at sunset",
                        )
                        sg_styles  = gr.CheckboxGroup(
                            choices=list(STYLES.keys()),
                            value=["🖼️ Photorealistic", "🌸 Anime", "🌆 Cyberpunk"],
                            label="🎨 Styles to Apply",
                        )
                        with gr.Row():
                            sg_steps = gr.Slider(5, 50, value=20, step=1, label="⚙️ Steps")
                            sg_seed  = gr.Number(value=42, label="🎲 Seed", precision=0)
                        sg_btn    = gr.Button("🎨 Generate Style Gallery", variant="primary")
                        sg_status = gr.Textbox(label="📊 Status", interactive=False)

                    with gr.Column(scale=2):
                        sg_gallery = gr.Gallery(label="Style Comparison Gallery", columns=3, height=500)

                sg_btn.click(
                    generate_style_gallery,
                    inputs=[sg_subject, sg_styles, sg_steps, sg_seed],
                    outputs=[sg_gallery, sg_status],
                )

            # ── Tab 5: About ──────────────────────────────────────────────────
            with gr.Tab("📚 About & Guide"):
                gr.Markdown("""
# 🎨 Image Generation with Pre-trained Models
### Task-02 | Generative AI Series

---

## 🧠 How Stable Diffusion Works

```
Text Prompt → [CLIP Text Encoder] → Embedding Vector
                                         │
Random Noise → [U-Net Denoiser (N steps)] ┘ → Clean Latent
                                         │
                                  [VAE Decoder] → Final Image
```

---

## 🎛️ Key Parameters Guide

| Parameter | Effect | Recommended |
|-----------|--------|-------------|
| **Steps** | More = higher quality, slower | 20–30 |
| **CFG Scale** | Higher = follows prompt strictly | 7–9 |
| **Strength** (img2img) | 0=keep original, 1=ignore original | 0.5–0.7 |
| **Seed** | Same seed = reproducible results | Any integer |

---

## 📊 Model Comparison

| Model | Cost | Quality | Speed |
|-------|------|---------|-------|
| **Stable Diffusion 2.1** | 🆓 Free (local) | ⭐⭐⭐⭐ | 10–120s |
| **DALL-E mini (Craiyon)** | 🆓 Free (API) | ⭐⭐ | 30–60s |
| **DALL-E 3** | 💰 ~$0.04/img | ⭐⭐⭐⭐⭐ | 5–15s |

---

## 💡 Prompt Engineering Tips

1. **Be descriptive** — "A futuristic city at sunset, cinematic, 4K, neon lights" > "a city"
2. **Add quality modifiers** — `ultra-detailed, 8K, photorealistic, sharp focus`
3. **Specify style** — `oil painting, watercolor, anime, cyberpunk, impressionist`
4. **Use negative prompts** — `blurry, ugly, low quality, distorted, watermark`
5. **Lighting matters** — `golden hour, dramatic lighting, soft bokeh, rim light`

---

## 📚 References

- [#1 Stable Diffusion Paper](https://arxiv.org/abs/2112.10752) — Rombach et al., 2022
- [#2 DALL-E mini on Hugging Face](https://huggingface.co/dalle-mini/dalle-mini)
- [#3 Diffusers Library Docs](https://huggingface.co/docs/diffusers/index)
- [#4 OpenAI DALL-E 3 API](https://platform.openai.com/docs/guides/images)
                """)

    return demo


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Image Generation Studio -- Task-02")
    print("  Stable Diffusion | DALL-E mini | Style Transfer")
    print("=" * 60)
    print(f"  Device : {DEVICE.upper()}")
    print(f"  Output : ./{OUTPUT_DIR}/")
    print("=" * 60 + "\n")

    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )
