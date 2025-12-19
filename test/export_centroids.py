import argparse
from pathlib import Path

import faiss
import numpy as np


DEFAULT_INDEX_PATH = "data/ivf_pq_index_200GB.faiss"
DEFAULT_OUTPUT_PATH = "data/centroids_200GB.npy"


def load_index(path: str = DEFAULT_INDEX_PATH) -> faiss.IndexIVF:
    index = faiss.read_index(path)
    if not index.is_trained:
        raise RuntimeError(f"Index at {path} is not trained; centroids are unavailable.")
    return index


def extract_coarse_centroids(index: faiss.IndexIVF) -> np.ndarray:
    """
    Extract the coarse quantizer centroids from an IVF-based FAISS index.
    """
    quantizer = index.quantizer
    # Prefer direct buffer access when available; otherwise fall back to reconstruct.
    if hasattr(quantizer, "xb"):
        raw = faiss.vector_to_array(quantizer.xb)
        centroids = raw.reshape(quantizer.ntotal, index.d)
        return centroids

    if hasattr(quantizer, "reconstruct_n"):
        return quantizer.reconstruct_n(0, quantizer.ntotal)

    raise AttributeError("Unable to extract centroids: quantizer exposes neither xb nor reconstruct_n.")


def save_centroids(centroids: np.ndarray, path: str = DEFAULT_OUTPUT_PATH) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.save(path, centroids)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract IVF coarse centroids into a .npy file.")
    parser.add_argument("--index-path", default=DEFAULT_INDEX_PATH, help="Path to the FAISS IVF index.")
    parser.add_argument("--output-path", default=DEFAULT_OUTPUT_PATH, help="Where to save the centroids .npy file.")
    args = parser.parse_args()

    index = load_index(args.index_path)
    centroids = extract_coarse_centroids(index)
    output_path = save_centroids(centroids, args.output_path)

    print(f"Index loaded from {args.index_path}")
    print(f"Centroids shape: {centroids.shape}, dtype: {centroids.dtype}")
    print(f"Saved centroids to {output_path}")


if __name__ == "__main__":
    main()
