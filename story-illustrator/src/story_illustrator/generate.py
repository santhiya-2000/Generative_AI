from typing import List, Dict, Optional, Tuple
import os
import torch
from PIL import Image
from diffusers import (
    StableDiffusionPipeline,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    DDIMScheduler,
)
try:
    from diffusers import LCMScheduler
    _HAS_LCM = True
except Exception:
    _HAS_LCM = False

from .prompts import build_prompt


class ImageGenerator:
    def __init__(
        self,
        model_id: str = "runwayml/stable-diffusion-v1-5",
        device: Optional[str] = None,
        torch_dtype: Optional[torch.dtype] = None,
        auth_token: Optional[str] = None,
        disable_safety_checker: bool = True,
        scheduler_name: str = "dpmpp_2m",
        fast_lcm: bool = False,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch_dtype or (torch.float16 if self.device == "cuda" else torch.float32)
        token = auth_token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
            use_safetensors=True,
            token=token,
        )
        # Optionally disable safety checker to avoid black images when flagged
        if disable_safety_checker:
            try:
                self.pipe.safety_checker = None
            except Exception:
                pass
        # Configure scheduler
        self._configure_scheduler(scheduler_name=scheduler_name, fast_lcm=fast_lcm)
        self.pipe.to(self.device)
        try:
            self.pipe.enable_attention_slicing()
        except Exception:
            pass
        # Optional performance features on CUDA
        if self.device == "cuda":
            try:
                # Enable xFormers memory-efficient attention if available
                self.pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                pass
            try:
                # VAE tiling helps with larger resolutions on limited VRAM
                self.pipe.enable_vae_tiling()
            except Exception:
                pass
            try:
                # Allow TF32 for faster matmuls on Ampere+ GPUs
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            except Exception:
                pass
            # Optional: compile UNet for potential speedup on PyTorch 2+
            try:
                if hasattr(torch, "compile"):
                    self.pipe.unet = torch.compile(self.pipe.unet, mode="max-autotune")
            except Exception:
                # Fallback silently if compile is unsupported
                pass

    def _configure_scheduler(self, scheduler_name: str = "dpmpp_2m", fast_lcm: bool = False) -> None:
        self.fast_lcm = False
        name = (scheduler_name or "").lower().strip()
        if fast_lcm and _HAS_LCM:
            try:
                self.pipe.scheduler = LCMScheduler.from_config(self.pipe.scheduler.config)
                # Load LCM LoRA for SD 1.5 if available; ignore errors if missing
                try:
                    self.pipe.load_lora_weights("latent-consistency/lcm-lora-sdv1-5")
                except Exception:
                    pass
                self.fast_lcm = True
                return
            except Exception:
                pass
        if name in ("dpmpp_2m", "dpm++ 2m", "dpmpp2m"):
            self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)
        elif name in ("euler_a", "euler a", "euler-ancestral"):
            self.pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(self.pipe.scheduler.config)
        elif name in ("ddim",):
            self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        else:
            # default
            self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)

    def generate(
        self,
        prompts: List[Tuple[str, str]],
        height: int = 512,
        width: int = 512,
        num_inference_steps: int = 28,
        guidance_scale: float = 7.5,
        seed: Optional[int] = None,
        batch_size: int = 2,
    ) -> List[Image.Image]:
        images: List[Image.Image] = []
        # Base generator for determinism; derive per-sample seeds from it
        base_seed = None
        if seed is not None and seed >= 0:
            base_seed = int(seed)

        # LCM typically works best at very low steps
        steps = num_inference_steps
        if getattr(self, "fast_lcm", False):
            steps = min(steps, 8)

        # Process in batches for better GPU utilization
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start : start + batch_size]
            pos_batch = [p for (p, _) in batch]
            neg_batch = [n for (_, n) in batch]

            gens = None
            if base_seed is not None:
                gens = [
                    torch.Generator(self.device).manual_seed(base_seed + start + i)
                    for i in range(len(batch))
                ]

            with torch.inference_mode():
                out = self.pipe(
                    prompt=pos_batch,
                    negative_prompt=neg_batch,
                    height=height,
                    width=width,
                    num_inference_steps=steps,
                    guidance_scale=guidance_scale,
                    generator=gens,
                )
            images.extend(out.images)
        return images

    def generate_from_summaries(
        self,
        summaries: List[Dict],
        style: str = "watercolor_illustration",
        identity_tags: str = "",
        output_dir: Optional[str] = None,
        **gen_kwargs,
    ) -> Tuple[List[Image.Image], List[str]]:
        prompts: List[Tuple[str, str]] = []
        pos_list: List[str] = []
        for sc in summaries:
            pos, neg = build_prompt(sc["summary"], style=style, identity_tags=identity_tags)
            prompts.append((pos, neg))
            pos_list.append(pos)
        images = self.generate(prompts, **gen_kwargs)
        # Optionally save images locally
        if output_dir:
            try:
                os.makedirs(output_dir, exist_ok=True)
                for i, img in enumerate(images):
                    fname = os.path.join(output_dir, f"scene_{i:02d}.png")
                    img.save(fname)
            except Exception:
                # Do not break pipeline if saving fails
                pass
        return images, pos_list
