# Kaden Mini (~4B Nemotron) QLoRA → Q4_0 `.tbin` v1.1

Fine-tunes **NVIDIA Nemotron-Mini-4B-Instruct** (~4B params) or **NVIDIA-Nemotron-3-Nano-4B-BF16** (3.97B Mamba-2 + Transformer hybrid) via **4-bit QLoRA**, teaches the **Kaden Mini** assistant persona, merges the LoRA adapter, and exports **CRC32C-verified Q4_0 `.tbin` v1.1** shards (`≤ 1.85 GB` each — **NOT GGUF**).

## Run on Free Colab / Kaggle T4 GPU (16 GB VRAM)
1. Open [`Kaden_Mini_Nemotron_QLoRA_to_tbin.ipynb`](Kaden_Mini_Nemotron_QLoRA_to_tbin.ipynb) in Google Colab or Kaggle with a **T4 GPU**.
2. Run all cells.
3. It outputs:
   - `kaden-mini-nemotron-q4.part00.tbin`, `part01.tbin` (~2.25 GB total in Q4_0, each under GitHub Releases' 2 GB single-file limit)
   - `kaden-mini-nemotron-q4.index.json`
   - `kaden-mini-nemotron-q4_tokenizer/`

## Note on License Attribution
Base models are governed by the **NVIDIA Open Model License**. Retain the original license and attribution notice when redistributing fine-tuned weights or `.tbin` exports.
