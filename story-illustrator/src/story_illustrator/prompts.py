from typing import Dict, Tuple, List

STYLE_TEMPLATES: Dict[str, Dict[str, List[str]]] = {
    "watercolor_illustration": {
        "positive": [
            "storybook illustration, cohesive visual narrative, watercolor, soft brush strokes, gentle lighting, cohesive palette",
            "highly detailed, clean outlines, professional children's book art",
        ],
        "negative": [
            "low quality, poorly drawn, extra limbs, disfigured, blurry, noisy, text, watermark, logo, signature",
        ],
    },
    "comic_ink": {
        "positive": [
            "comic book panel, inked line art, halftone shading, dynamic composition, cinematic framing, high contrast",
            "coherent character design across panels, consistent costume and hair",
        ],
        "negative": [
            "low quality, extra fingers, disfigured, lowres, watermark, text, jpeg artifacts",
        ],
    },
    "studio_ghibli": {
        "positive": [
            "Studio Ghibli style, whimsical, soft lighting, anime-inspired, painterly backgrounds, expressive characters",
            "storybook composition, consistent character identity",
        ],
        "negative": [
            "low quality, deformed, nsfw, text, watermark, logo",
        ],
    },
}


def build_prompt(summary: str, style: str = "watercolor_illustration", identity_tags: str = "") -> Tuple[str, str]:
    base = STYLE_TEMPLATES.get(style, STYLE_TEMPLATES["watercolor_illustration"])  # fallback
    positive = ", ".join([summary, identity_tags] + base["positive"]).strip().strip(", ")
    negative = ", ".join(base["negative"]).strip()
    return positive, negative
