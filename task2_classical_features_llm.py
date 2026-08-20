"""
Task 2 - Classical image-processing features + LLM interpretation of numbers only.

Pipeline: preprocess -> Otsu threshold -> morphological cleanup ->
connected-component labeling -> regionprops_table -> text summary -> local LLM.

The LLM never sees pixels here, only the numeric/text summary, which is the
"numbers-first" arm referenced in Task 5's comparison question.
"""
import json

import numpy as np
import pandas as pd
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects, opening, closing, disk
from skimage.measure import label, regionprops_table

try:
    import ollama
except ImportError:
    ollama = None

from task1_data_prep_vlm import preprocess_image


# --------------------------------------------------------------------------
# 1. Otsu threshold + morphological cleanup
# --------------------------------------------------------------------------
def segment_otsu(gray_img: np.ndarray, min_object_px: int = 15) -> np.ndarray:
    """Binary segmentation via global Otsu threshold, then morphological
    opening (removes speckle/noise) and closing (fills small internal gaps),
    then a small-object filter to drop residual noise blobs.
    """
    thresh = threshold_otsu(gray_img)
    binary = gray_img > thresh

    selem = disk(1)
    binary = opening(binary, selem)
    binary = closing(binary, selem)
    binary = remove_small_objects(binary, min_size=min_object_px)
    return binary


# --------------------------------------------------------------------------
# 2. Connected components + regionprops
# --------------------------------------------------------------------------
PROPERTIES = ["label", "area", "eccentricity", "solidity", "mean_intensity"]


def extract_regionprops(gray_img: np.ndarray, binary_mask: np.ndarray) -> pd.DataFrame:
    labeled = label(binary_mask)
    table = regionprops_table(labeled, intensity_image=gray_img, properties=PROPERTIES)
    return pd.DataFrame(table)


# --------------------------------------------------------------------------
# 3. Numeric summary -> text (this is ALL the LLM receives)
# --------------------------------------------------------------------------
def summarize_regionprops(df: pd.DataFrame, image_id: str) -> str:
    if len(df) == 0:
        return f"Image {image_id}: 0 objects detected after segmentation."

    n = len(df)
    area_mean, area_std = df["area"].mean(), df["area"].std()
    ecc_mean = df["eccentricity"].mean()
    sol_mean = df["solidity"].mean()
    intensity_mean = df["mean_intensity"].mean()

    summary = (
        f"Image {image_id}: {n} connected components detected after Otsu "
        f"segmentation and morphological cleanup.\n"
        f"- Area (px): mean={area_mean:.1f}, std={area_std:.1f}, "
        f"min={df['area'].min():.0f}, max={df['area'].max():.0f}\n"
        f"- Eccentricity: mean={ecc_mean:.3f} (0=circle, 1=line-like)\n"
        f"- Solidity: mean={sol_mean:.3f} (area / convex-hull area; "
        f"lower values indicate irregular or merged/touching shapes)\n"
        f"- Mean intensity within object masks (0-255 scale): {intensity_mean:.1f}"
    )
    return summary


# --------------------------------------------------------------------------
# 4. LLM interpretation of the text summary
# --------------------------------------------------------------------------
NUMBERS_FIRST_PROMPT_TEMPLATE = """You are given only a numeric/statistical summary
of segmented objects in a microscopy image. You have NOT seen the image itself.
Do not invent visual details that are not implied by the numbers.

Summary:
{summary}

Produce two things:
1. A single paragraph, plain-language narrative interpretation of what these
   statistics suggest about the image content.
2. A JSON record on its own line, matching exactly this schema:
{{
  "n_objects": integer,
  "density_class": one of "sparse", "moderate", "dense",
  "shape_regularity": one of "regular", "mixed", "irregular",
  "quality_flag": one of "reliable", "check_manually", "insufficient_data"
}}
"""


def run_numbers_first_llm(summary_text: str, model: str = "llama3.2") -> str:
    if ollama is None:
        raise RuntimeError("ollama python package not installed; pip install ollama")
    prompt = NUMBERS_FIRST_PROMPT_TEMPLATE.format(summary=summary_text)
    response = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}])
    return response["message"]["content"]


def process_image_classical_plus_llm(image_path: str, image_id: str):
    gray = preprocess_image(image_path)
    mask = segment_otsu(gray)
    df = extract_regionprops(gray, mask)
    summary = summarize_regionprops(df, image_id)
    llm_output = run_numbers_first_llm(summary)
    return {"summary_text": summary, "regionprops": df, "llm_output": llm_output}


if __name__ == "__main__":
    import glob
    sample_image = sorted(glob.glob("nuclei_dataset/train/images/*.png"))[0]
    gray = preprocess_image(sample_image)
    mask = segment_otsu(gray)
    df = extract_regionprops(gray, mask)
    print(summarize_regionprops(df, image_id="train_000"))
    print(f"\n({len(df)} objects extracted; regionprops columns: {list(df.columns)})")
    print("LLM interpretation step requires `ollama serve` + `ollama pull llama3.2` locally.")
