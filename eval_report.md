# Nemotron 3.5 Super VL `.tbin` Test Report

- Checkpoint Step: `94` | Loss: `0.01956133544445038` | Val Loss: `0.04958977084606886`
- Vision Flag Set: `True` | Load Time (CRC32C verified): `1220.44 ms`

## Text-Only Prompts (Pure NumPy)

### Identity
- Output: `I am Nemotron 3.5 Super VL Mini, a hybrid Mamba-2, GQA, sparse`
- Speed: `64` tok in `940.5 ms` (`68.05 tok/s`)

### Mamba-2
- Output: `Mamba-2 is a selective state-space sequence layer that processe`
- Speed: `64` tok in `968.0 ms` (`66.11 tok/s`)

### GQA
- Output: `GQA shares key and value heads across multiple query heads to r`
- Speed: `64` tok in `1011.3 ms` (`63.29 tok/s`)

### MoE
- Output: `MoE routes each token to a small subset of specialized FFN expe`
- Speed: `64` tok in `998.1 ms` (`64.12 tok/s`)

## Image + Text Multimodal Prompts (ViT + 2x2 Spatial Merge)

### Red square (expected: `A red square.`)
- Output: `A red square.` | Match: **`PASS`**
- Speed: `14` tok in `603.6 ms` (`23.19 tok/s`)

### Green bar (expected: `A green bar.`)
- Output: `A green border.` | Match: **`FAIL`**
- Speed: `16` tok in `630.5 ms` (`25.38 tok/s`)

### Blue border (expected: `A blue border.`)
- Output: `A blue bar.` | Match: **`FAIL`**
- Speed: `12` tok in `572.0 ms` (`20.98 tok/s`)

