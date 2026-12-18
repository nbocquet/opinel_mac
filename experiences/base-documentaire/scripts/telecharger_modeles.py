"""Télécharge les modèles de l'expérience à des révisions épinglées (Opinel N°8 : ./opinel setup)."""
from pathlib import Path

from huggingface_hub import snapshot_download

ICI = Path(__file__).resolve().parent.parent
MODELES = {
    # Génération : Qwen3.5 9B instruct, quantifié 4 bits pour MLX (Apache 2.0).
    "qwen3.5-9b-mlx-4bit": ("mlx-community/Qwen3.5-9B-MLX-4bit", "938d8919941c6e7efd3c7150eff7fe9d12afa631"),
    # Embeddings multilingues (Apache 2.0).
    "qwen3-embedding-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
}

if __name__ == "__main__":
    for nom, (depot, revision) in MODELES.items():
        dossier = ICI / "models" / nom
        print(f"{depot}@{revision} -> {dossier}", flush=True)
        snapshot_download(depot, revision=revision, local_dir=dossier)
