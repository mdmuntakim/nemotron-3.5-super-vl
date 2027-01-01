# nemotron-3.5-super-vl

Scaled, CPU-friendly implementation modeled after **NVIDIA Nemotron 3.5 Super VL** (Hybrid **Mamba-2** + **Grouped-Query Attention** + **Sparse MoE** + **Vision-Language Encoder**), exported to custom **Q4_0 `.tbin` v1.1** (with vision projector header flags and CRC32C checksums), runnable via a standalone **pure-NumPy multimodal CLI**, and trained in chained **350-minute GitHub Actions loops**.

## Architecture (`config.py`, `model.py`)
- **Scaled Profile (`GH_25M_PROFILE`):** ~24–25M total params / ~8–10M active params per token (`d_model=384`, 6 layers: `["mamba", "mamba", "attn", "mamba", "mamba", "attn"]`, 8 routed SwiGLU experts top-2 + 1 shared expert).
- **Vision Encoder & Projector:** Patch ViT encoder (`64×64` RGB, patch `8×8`) + 2×2 spatial-merge MLP projector (`64 -> 16` visual tokens).
- **Reference Blueprint:** `REF_120B_PROFILE` in `config.py` documents the full `120B` / `12B`-active structural blueprint.

## CLI Inference (Text & Image+Text — No PyTorch Required)
```bash
pip install numpy
gh release download latest-checkpoint -R mdmuntakim/nemotron-3.5-super-vl -p nemotron-3.5-super-vl.tbin --clobber
python infer_tbin.py --tbin nemotron-3.5-super-vl.tbin --verify
python infer_tbin.py --tbin nemotron-3.5-super-vl.tbin --interactive
```

## Chained 350-Minute GitHub Actions Pipeline
Workflow: `.github/workflows/train_and_build_tbin.yml` (`workflow_dispatch` + `50 */5 * * *` fallback cron).
Add a Personal Access Token (`repo` + `workflow` scopes) as repository secret **`PAT_TOKEN`** in **Settings → Secrets and variables → Actions** to enable automatic recursive 350-minute handoffs.
