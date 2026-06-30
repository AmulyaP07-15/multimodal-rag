import numpy as np
from .base import Embedder


class ClipEmbedder(Embedder):
    """open_clip text and image encoders into one shared space.

    Default is ViT-L-14 (laion2b, dim 768): a solid retrieval-quality jump over
    ViT-B-32 that runs on CPU or GPU.

    For the strongest retrieval, switch to SigLIP2 (wants a GPU, dim 1024):
        ClipEmbedder(model="ViT-L-16-SigLIP2-256", pretrained="webli", device="cuda")

    Nothing downstream changes when you swap: the index sizes itself from the
    probed `dim`, and the retriever and arms talk only to embed_text/embed_images.
    """
    def __init__(self, model="ViT-L-14", pretrained="laion2b_s32b_b82k",
                 device="cpu", normalize=True):
        import open_clip
        import torch
        self.torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(model)
        self.model.eval().to(device)
        self.device, self.normalize = device, normalize
        # Probe the real output width through the public path (works for CLIP and
        # SigLIP2, survives version changes that move internal attributes).
        with torch.no_grad():
            self.dim = self.model.encode_text(
                self.tokenizer(["x"]).to(device)
            ).shape[-1]

    def _post(self, feats):
        # Unit-norm so inner product == cosine, which is what the IP index expects.
        # Correct for both CLIP and SigLIP retrieval.
        if self.normalize:
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype("float32")

    def embed_text(self, texts):
        toks = self.tokenizer(texts).to(self.device)
        with self.torch.no_grad():
            return self._post(self.model.encode_text(toks))

    def embed_images(self, image_paths):
        from PIL import Image, ImageFile
        ImageFile.LOAD_TRUNCATED_IMAGES = True   # some WebQA jpegs are truncated
        imgs = self.torch.stack(
            [self.preprocess(Image.open(p).convert("RGB")) for p in image_paths]
        ).to(self.device)
        with self.torch.no_grad():
            return self._post(self.model.encode_image(imgs))
