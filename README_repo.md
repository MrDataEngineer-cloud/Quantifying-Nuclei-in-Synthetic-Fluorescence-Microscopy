# Biomedical Image Analysis Pipeline

Synthetic stained-nuclei fluorescence microscopy pipeline: preprocessing/EDA,
multimodal VLM prompting, classical (Otsu) segmentation, U-Net segmentation,
and an end-to-end hybrid pipeline with LLM-based structured interpretation.

Student: Muhamad Rana Talha

## Contents

| File | Purpose |
|---|---|
| `make_dataset.py` | Generates the synthetic 112-image nuclei dataset (`nuclei_dataset/`) |
| `task1_data_prep_vlm.py` | Preprocessing, EDA, naive vs. optimized VLM prompting, determinism check |
| `task2_classical_features_llm.py` | Otsu segmentation, regionprops feature extraction, numbers-first LLM interpretation |
| `task3_unet.py` | Compact U-Net model, training loop, Dice/IoU metrics, prediction visualization |
| `task4_hybrid_pipeline.py` | End-to-end hybrid pipeline on unseen test images, aggregated CSV export |
| `task5_report_outline.md` | Discussion question outline used while drafting the report |
| `biomedical_pipeline.ipynb` | Colab notebook running all of the above end to end |
| `requirements.txt` | Python dependencies |
| `test_pipeline_results.csv` | Aggregated Task 4 output (regenerate by re-running the pipeline) |
| `metadata.csv`, `dataset_summary.json` | Ground-truth metadata for the generated dataset |

## Requirements

- Python packages: `pip install -r requirements.txt`
- [Ollama](https://ollama.com) running locally with `llama3.2` and
  `llama3.2-vision` pulled, for the LLM/VLM steps (Tasks 1, 2, 4)
- A CUDA GPU is optional but recommended for Task 3 (U-Net training)

**Known issue:** `llama3.2-vision` currently fails to load under Ollama
v0.30.0+ with `error loading model: unknown model architecture: 'mllama'`,
a confirmed upstream regression. Workaround: pin to a pre-v0.30.0 Ollama
release. See Section 1 of the report for details.

## Running

```bash
pip install -r requirements.txt
python make_dataset.py
python task1_data_prep_vlm.py   # EDA (Ollama required for VLM sections)
python task2_classical_features_llm.py
python task3_unet.py            # trains U-Net, saves unet_nuclei.pt
python task4_hybrid_pipeline.py # requires unet_nuclei.pt
```

Or open `biomedical_pipeline.ipynb` in Google Colab and run cells top to
bottom (recommended — includes GPU support and Ollama setup cells).

## License

Dataset is synthetic (CC0, per `make_dataset.py`). Code provided as-is for
coursework purposes.
