from typing import List, Tuple, Optional
import torch
import open_clip
from PIL import Image


class CLIPScorer:
    def __init__(
        self,
        model_name: str = "ViT-B-32-quickgelu",
        pretrained: str = "laion400m_e32",
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()

    @torch.no_grad()
    def clipscore(self, images: List[Image.Image], texts: List[str]) -> List[float]:
        assert len(images) == len(texts)
        image_inputs = torch.stack([self.preprocess(im.convert("RGB")) for im in images]).to(self.device)
        text_inputs = self.tokenizer(texts).to(self.device)
        image_features = self.model.encode_image(image_inputs)
        text_features = self.model.encode_text(text_inputs)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        sims = (image_features * text_features).sum(dim=-1)
        return sims.detach().float().cpu().tolist()


def clipscore_batch(images: List[Image.Image], texts: List[str]) -> List[float]:
    scorer = CLIPScorer()
    return scorer.clipscore(images, texts)
