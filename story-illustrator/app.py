import os
from typing import List, Dict

import gradio as gr
from PIL import Image

from src.story_illustrator import (
    split_story_into_summaries,
    build_prompt,
    ImageGenerator,
    clipscore_batch,
)


STYLES = [
    "watercolor_illustration",
    "comic_ink",
    "studio_ghibli",
]


def run_pipeline(
    story_text: str,
    style: str,
    identity_tags: str,
    max_scenes: int,
    width: int,
    height: int,
    steps: int,
    guidance: float,
    seed: int,
    batch_size: int,
    disable_safety_checker: bool,
    scheduler_name: str,
    fast_lcm: bool,
    output_dir: str,
) -> tuple[List[Image.Image], List[List[str]]]:
    if not story_text or not story_text.strip():
        return [], []

    summaries: List[Dict] = split_story_into_summaries(story_text, max_scenes=max_scenes)
    if not summaries:
        return [], []

    gen = ImageGenerator(
        disable_safety_checker=disable_safety_checker,
        scheduler_name=scheduler_name,
        fast_lcm=bool(fast_lcm),
    )
    images, pos_prompts = gen.generate_from_summaries(
        summaries,
        style=style,
        identity_tags=identity_tags,
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=guidance,
        seed=(seed if seed >= 0 else None),
        batch_size=max(1, int(batch_size)),
        output_dir=(output_dir.strip() or None),
    )

    # compute CLIPScore against positive prompts
    try:
        scores = clipscore_batch(images, pos_prompts)
    except Exception:
        scores = [None] * len(images)

    table = []
    for i, (sc, prompt, score) in enumerate(zip(summaries, pos_prompts, scores)):
        table.append([str(i), sc["summary"], prompt, "" if score is None else f"{score:.3f}"])

    return images, table


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Story Illustrator") as demo:
        gr.Markdown("""
        # Story Illustrator
        Paste a short story and generate a sequence of coherent illustrations using Stable Diffusion.
        """)
        with gr.Row():
            story = gr.Textbox(label="Story Text", lines=10, placeholder="Paste your story here...")
        with gr.Row():
            style = gr.Dropdown(choices=STYLES, value=STYLES[0], label="Illustration Style")
            identity = gr.Textbox(label="Identity Tags (repeatable)", placeholder="e.g., Lily (red scarf), Max (brown dog), cottage")
            max_scenes = gr.Slider(1, 10, value=6, step=1, label="Max Scenes")
        with gr.Row():
            width = gr.Slider(256, 1024, value=512, step=64, label="Width")
            height = gr.Slider(256, 1024, value=512, step=64, label="Height")
        with gr.Row():
            steps = gr.Slider(10, 60, value=28, step=1, label="Inference Steps")
            guidance = gr.Slider(1.0, 12.0, value=7.5, step=0.5, label="Guidance Scale")
            seed = gr.Number(value=-1, precision=0, label="Seed (-1 for random)")
            batch_size = gr.Slider(1, 4, value=1, step=1, label="Batch Size (per GPU call)")
            disable_safety = gr.Checkbox(value=True, label="Disable Safety Checker (avoid black images)")
        with gr.Row():
            scheduler = gr.Dropdown(choices=["dpmpp_2m", "euler_a", "ddim"], value="dpmpp_2m", label="Scheduler")
            fast_lcm = gr.Checkbox(value=False, label="Fast LCM mode (very few steps)")
            outdir = gr.Textbox(label="Output Folder (save images)", value="", placeholder="e.g., outputs/session1")
        run = gr.Button("Generate Illustrations")

        gallery = gr.Gallery(label="Generated Scenes", columns=3, height=512)
        table = gr.Dataframe(headers=["scene_id", "summary", "prompt", "clipscore"], wrap=True)

        run.click(
            fn=run_pipeline,
            inputs=[story, style, identity, max_scenes, width, height, steps, guidance, seed, batch_size, disable_safety, scheduler, fast_lcm, outdir],
            outputs=[gallery, table],
        )

        gr.Markdown("""
        Tip: Identity tags like repeating character names and key attributes (e.g., "Lily with red scarf") can improve cross-scene consistency.
        """)
    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch()
