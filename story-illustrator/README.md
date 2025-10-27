# Story Illustrator

Generate a sequence of illustrations from a short story using Stable Diffusion, with automatic scene extraction, prompt templating, and optional CLIPScore evaluation. Includes a Gradio UI.

## Quickstart

1) Python 3.10+ and a CUDA GPU recommended (CPU works but is slow).

2) Install dependencies:

```bash
pip install -r requirements.txt
```

3) (Optional) Set a Hugging Face token if needed for model access:

- Windows PowerShell:
```powershell
$env:HUGGINGFACE_TOKEN="hf_..."
```
- Or create a .env and set HF_TOKEN/HUGGINGFACE_TOKEN.

4) Launch the UI:

```bash
python app.py
```
Paste a story, choose a style, and click Generate.

## Project Structure

- `app.py` — Gradio UI
- `src/story_illustrator/`
  - `__init__.py` — package exports
  - `scenes.py` — story-to-scene summaries
  - `prompts.py` — style templates and prompt builder
  - `generate.py` — Stable Diffusion generation pipeline
  - `eval.py` — CLIPScore utilities

## Programmatic Usage

```python
from src.story_illustrator import split_story_into_summaries, ImageGenerator

story = """Lily finds a red scarf in the forest. She meets Max the dog. They return to the cottage."""
summaries = split_story_into_summaries(story, max_scenes=3)
gen = ImageGenerator()
images, prompts = gen.generate_from_summaries(summaries, style="watercolor_illustration", identity_tags="Lily (red scarf), Max (brown dog), cottage", width=512, height=512, num_inference_steps=28, guidance_scale=7.5, seed=123)
for i, img in enumerate(images):
    img.save(f"scene_{i}.png")
```

## Evaluation (CLIPScore)
CLIPScore is computed between generated images and their positive prompts. In the UI, scores appear in the table. Programmatically:

```python
from src.story_illustrator import clipscore_batch
scores = clipscore_batch(images, prompts)
```

## Tips for Consistency
- Repeat identity tags across scenes, e.g., "Lily (red scarf), Max (brown dog), cottage".
- Keep a fixed style template.
- Use a fixed seed for reproducibility.

## Reporting Guidance
- Include method overview, dataset or input description, parameters (model id, steps, guidance), and results (images + CLIPScore).
- Analyze the impact of identity tags and style constraints on cross-scene coherence.
- Discuss limitations (character drift, background changes) and potential improvements (LoRA, ControlNet, reference-only pipelines).

## Notes
- Default model: `runwayml/stable-diffusion-v1-5`. You can switch by passing `model_id` to `ImageGenerator`.
- GPU VRAM ≥ 6–8GB recommended for 512×512.
