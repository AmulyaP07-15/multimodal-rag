from dataclasses import dataclass


@dataclass
class Config:
    # Embeddings (shared CLIP space for text and images)
    clip_model: str = "ViT-L-14"
    clip_pretrained: str = "laion2b_s32b_b82k"
    embed_dim: int = 768            # probed at runtime; 768 for ViT-L-14, 1024 for SigLIP2
    normalize: bool = True          # unit-norm so inner product == cosine
    device: str = "cpu"             # "cuda" if you have a GPU

    # Index: the only component that changes between experiment arms
    index_kind: str = "flat"        # flat | pq | turboquant
    pq_m: int = 64                  # PQ subquantizers (dim must divide by m; 512/768/1024 all do)
    pq_nbits: int = 8

    # Retrieval
    top_k: int = 8

    # Data (WebQA)
    webqa_json: str = "./data/WebQA_train_val.json"
    webqa_tsv: str = "./data/imgs.tsv"
    webqa_lineidx: str = "./data/imgs.lineidx"
    image_cache: str = "./data/img_cache"
    splits: tuple = ("val",)        # which WebQA splits to pull questions from
    n_questions: int = 300          # subset size; the corpus is all their pos+neg facts
    include_distractors: bool = True  # negatives make retrieval non-trivial

    # Generation
    generator: str = "api_vlm"
    gen_model: str = "claude"

    seed: int = 0
