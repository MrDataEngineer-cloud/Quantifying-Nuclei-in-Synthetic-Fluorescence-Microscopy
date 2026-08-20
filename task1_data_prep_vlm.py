"""
Task 1 - Data preparation, EDA, and multimodal VLM prompting
Modality: synthetic DAPI-stained fluorescence microscopy (nuclei)
Dataset root: nuclei_dataset/{train,val,test}/images

Requires a local Ollama server (`ollama serve`) with `llama3.2-vision` pulled
for the VLM sections. The preprocessing/EDA section has no such dependency.
"""
import base64
import json
import glob
import os
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

try:
    import ollama
except ImportError:
    ollama = None  # VLM sections will raise a clear error if actually called

DATASET_ROOT = "nuclei_dataset"
IMG_SIZE = 256


# --------------------------------------------------------------------------
# 1a. Preprocessing: grayscale + resize
# --------------------------------------------------------------------------
def preprocess_image(path: str, size: int = IMG_SIZE) -> np.ndarray:
    """Load an image, convert to single-channel grayscale, resize to (size,size).

    Grayscale conversion uses OpenCV's standard luminance weighting
    (0.299 R + 0.587 G + 0.114 B), which for this DAPI-style blue-channel-
    dominant stain still preserves nucleus/background contrast because the
    blue channel drives most of the luminance signal here.
    """
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return resized


# --------------------------------------------------------------------------
# 1b. EDA: 3-sample grid + intensity histogram
# --------------------------------------------------------------------------
def eda_grid_and_histogram(split: str = "train", n_samples: int = 3,
                            out_path: str = "eda_grid_histogram.png"):
    image_paths = sorted(glob.glob(os.path.join(DATASET_ROOT, split, "images", "*.png")))[:n_samples]
    if len(image_paths) < n_samples:
        raise RuntimeError(f"Expected at least {n_samples} images in {split}/images")

    processed = [preprocess_image(p) for p in image_paths]

    fig, axes = plt.subplots(2, n_samples, figsize=(4 * n_samples, 7))
    for i, (p, img) in enumerate(zip(image_paths, processed)):
        axes[0, i].imshow(img, cmap="gray")
        axes[0, i].set_title(Path(p).stem, fontsize=10)
        axes[0, i].axis("off")

        axes[1, i].hist(img.ravel(), bins=64, range=(0, 255), color="steelblue")
        axes[1, i].set_title("Intensity histogram", fontsize=9)
        axes[1, i].set_xlabel("Pixel value")
        axes[1, i].set_ylabel("Count")

    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------
# 2. Multimodal VLM: naive vs optimized (schema-constrained) prompting
# --------------------------------------------------------------------------
NAIVE_PROMPT = "Describe this medical image and diagnose any issues."

OPTIMIZED_PROMPT = """You are assisting with image description ONLY. You are not a
diagnostic tool and must not offer a diagnosis, disease name, or clinical
recommendation of any kind.

Describe strictly what is visually present in the image. If a property
cannot be determined with confidence from the image alone, use the literal
string "uncertain" rather than guessing.

Return ONLY valid JSON, no other text, matching exactly this schema:
{
  "modality": string,        // imaging modality as best determined from visual cues, or "uncertain"
  "tissue_type": string,     // apparent tissue/sample type, or "uncertain"
  "notable_features": [string],  // list of visually observable features (shape, staining pattern, density, artifacts)
  "image_quality": string    // one of: "good", "moderate", "poor", or "uncertain"
}
"""


def _image_to_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def run_vlm_prompt(image_path: str, prompt: str, model: str = "llama3.2-vision") -> str:
    if ollama is None:
        raise RuntimeError("ollama python package not installed; pip install ollama")
    try:
        response = ollama.chat(
            model=model,
            messages=[{
                "role": "user",
                "content": prompt,
                "images": [_image_to_b64(image_path)],
            }],
        )
    except Exception as e:
        raise RuntimeError(
            f"Ollama call failed for model '{model}': {e}\n"
            f"Check that `ollama serve` is running and `ollama pull {model}` "
            f"completed successfully (`ollama list` should show it)."
        ) from e
    return response["message"]["content"]


def compare_naive_vs_optimized(image_path: str):
    naive_out = run_vlm_prompt(image_path, NAIVE_PROMPT)
    optimized_raw = run_vlm_prompt(image_path, OPTIMIZED_PROMPT)
    try:
        optimized_json = json.loads(optimized_raw)
    except json.JSONDecodeError:
        optimized_json = {"parse_error": True, "raw": optimized_raw}
    return {"naive": naive_out, "optimized": optimized_json}


# --------------------------------------------------------------------------
# 3. Non-determinism check: run optimized prompt 3x on the same image
# --------------------------------------------------------------------------
def determinism_check(image_path: str, n_runs: int = 3, model: str = "llama3.2-vision"):
    runs = []
    for i in range(n_runs):
        raw = run_vlm_prompt(image_path, OPTIMIZED_PROMPT, model=model)
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"parse_error": True, "raw": raw}
        runs.append(parsed)

    # Simple field-level agreement check across runs, useful evidence for the report
    fields = ["modality", "tissue_type", "image_quality"]
    agreement = {}
    for f in fields:
        values = [r.get(f) for r in runs if isinstance(r, dict)]
        agreement[f] = {"values": values, "all_identical": len(set(map(str, values))) == 1}

    return {"runs": runs, "field_agreement": agreement}


if __name__ == "__main__":
    grid_path = eda_grid_and_histogram(split="train", n_samples=3)
    print("Saved EDA grid to:", grid_path)

    sample_image = sorted(glob.glob(os.path.join(DATASET_ROOT, "train", "images", "*.png")))[0]
    print("Sample image for VLM sections:", sample_image)
    print("VLM sections require `ollama serve` + `ollama pull llama3.2-vision` "
          "running locally; call compare_naive_vs_optimized() / determinism_check() "
          "with that image path once your Ollama server is up.")
