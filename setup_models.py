"""Populate the standard Hugging Face model cache for offline use."""
from pathlib import Path
from huggingface_hub import snapshot_download


if __name__ == "__main__":
    for model, weights in (("BAAI/bge-m3", "pytorch_model.bin"),
                           ("Qwen/Qwen3-1.7B", "model*.safetensors")):
        print(model, flush=True)
        folder = snapshot_download(model, allow_patterns=[
            "model.safetensors.index.json",
            weights, "config.json", "tokenizer*.json", "sentencepiece.bpe.model",
            "special_tokens_map.json", "generation_config.json", "merges.txt", "vocab.json",
        ], max_workers=2)
        if not any(Path(folder).glob(weights)):
            raise RuntimeError(f"Missing weights for {model}")
