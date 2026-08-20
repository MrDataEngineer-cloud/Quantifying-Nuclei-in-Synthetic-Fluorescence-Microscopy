"""
Task 4 - End-to-end hybrid pipeline on unseen test images.

Test image -> trained U-Net mask -> scikit-image feature extraction
           -> LLM structured JSON + narrative -> aggregated CSV

Output: test_pipeline_results.csv
"""
import glob
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from skimage.measure import label, regionprops_table

from task1_data_prep_vlm import preprocess_image
from task2_classical_features_llm import PROPERTIES, run_numbers_first_llm
from task3_unet import UNet, IMG_SIZE

try:
    import ollama
except ImportError:
    ollama = None


@torch.no_grad()
def unet_predict_mask(model, gray_img: np.ndarray, device, threshold=0.5) -> np.ndarray:
    img = gray_img.astype(np.float32) / 255.0
    img_t = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)
    logits = model(img_t)
    pred = (torch.sigmoid(logits) > threshold).float().cpu().squeeze().numpy()
    return pred.astype(np.uint8)


def summarize_for_llm(df: pd.DataFrame, image_id: str) -> str:
    if len(df) == 0:
        return f"Image {image_id}: 0 objects detected in the U-Net predicted mask."
    return (
        f"Image {image_id}: {len(df)} connected components in the U-Net predicted "
        f"mask.\n"
        f"- Area (px): mean={df['area'].mean():.1f}, std={df['area'].std():.1f}\n"
        f"- Eccentricity: mean={df['eccentricity'].mean():.3f}\n"
        f"- Solidity: mean={df['solidity'].mean():.3f}\n"
        f"- Mean intensity: {df['mean_intensity'].mean():.1f}"
    )


def parse_llm_json(raw_text: str) -> dict:
    """The LLM is instructed to return a narrative paragraph plus a JSON
    record on its own line. Extract the last valid JSON object found."""
    start = raw_text.rfind("{")
    end = raw_text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return {"parse_error": True, "raw": raw_text}
    try:
        return json.loads(raw_text[start:end + 1])
    except json.JSONDecodeError:
        return {"parse_error": True, "raw": raw_text}


def _call_llm_with_retry(summary_text: str, max_retries: int = 3, delay_seconds: float = 3.0):
    """Ollama calls can intermittently time out under load (e.g. a shared GPU
    also holding a large vision model in memory). Retry a few times with a
    short delay before giving up."""
    import time
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            return run_numbers_first_llm(summary_text)
        except Exception as e:
            last_error = e
            if attempt < max_retries:
                time.sleep(delay_seconds)
    raise last_error


def run_hybrid_pipeline(root="nuclei_dataset", split="test",
                         checkpoint="unet_nuclei.pt",
                         out_csv="test_pipeline_results.csv"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()

    image_paths = sorted(glob.glob(os.path.join(root, split, "images", "*.png")))
    records = []

    for path in image_paths:
        image_id = Path(path).stem
        gray = preprocess_image(path, size=IMG_SIZE)
        mask = unet_predict_mask(model, gray, device)

        labeled = label(mask)
        table = regionprops_table(labeled, intensity_image=gray, properties=PROPERTIES)
        df = pd.DataFrame(table)

        summary_text = summarize_for_llm(df, image_id)

        if ollama is not None:
            try:
                llm_raw = _call_llm_with_retry(summary_text)
                llm_json = parse_llm_json(llm_raw)
            except Exception as e:
                llm_raw, llm_json = "", {"parse_error": True, "error": str(e)}
        else:
            llm_raw, llm_json = "", {"parse_error": True, "error": "ollama not available"}

        record = {
            "image_id": image_id,
            "n_objects_unet": int(len(df)),
            "mean_area_px": float(df["area"].mean()) if len(df) else 0.0,
            "mean_eccentricity": float(df["eccentricity"].mean()) if len(df) else None,
            "mean_solidity": float(df["solidity"].mean()) if len(df) else None,
            "mean_intensity": float(df["mean_intensity"].mean()) if len(df) else None,
            "llm_n_objects": llm_json.get("n_objects"),
            "llm_density_class": llm_json.get("density_class"),
            "llm_shape_regularity": llm_json.get("shape_regularity"),
            "llm_quality_flag": llm_json.get("quality_flag"),
            "llm_parse_error": llm_json.get("parse_error", False),
        }
        records.append(record)

    results_df = pd.DataFrame(records)
    results_df.to_csv(out_csv, index=False)
    return results_df


if __name__ == "__main__":
    df = run_hybrid_pipeline()
    print(df.to_string(index=False))
    print("\nSaved:", "test_pipeline_results.csv")
