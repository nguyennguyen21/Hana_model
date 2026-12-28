# MobileCLIP-S0 local sidecar

Hana's Rust API talks to this optional inference sidecar over loopback only. The
sidecar uses Apple's official `ml-mobileclip` implementation and a checkpoint
downloaded by the operator; it does not download weights or send images to a
remote API.

## 1. Prepare the model

1. Create a separate Python 3.10 environment (the upstream setup examples use
   Python 3.10) rather than reusing Hana's currently detected Python 3.14
   installation; compatibility of that 3.14 environment has not been verified.
2. Follow the official
   [Apple ml-mobileclip repository](https://github.com/apple/ml-mobileclip)
   installation instructions for that environment.
3. Install PyTorch, Pillow, and the official `ml-mobileclip` package by following
   that repository's current installation instructions.
4. Download the **MobileCLIP-S0** checkpoint from the
   [official Hugging Face model page](https://huggingface.co/apple/MobileCLIP-S0)
   and store it locally. Review and accept the model license before use.

## 2. Start the sidecar

In PowerShell, from the Hana workspace:

```powershell
$env:HANA_MOBILECLIP_CHECKPOINT = "C:\Models\MobileCLIP-S0.pt"
$env:HANA_MOBILECLIP_PORT = "8099"
python tools\mobileclip_sidecar.py
```

The exact checkpoint filename depends on the file downloaded from the model
page. The process binds to `127.0.0.1` only. CUDA is selected when PyTorch sees a
CUDA device; otherwise inference runs on CPU.

## 3. Use in Hana

Hana defaults to `http://127.0.0.1:8099`. Optional override:

```powershell
$env:HANA_MOBILECLIP_URL = "http://127.0.0.1:8099"
```

Open Image Lab, confirm MobileCLIP-S0 reports **online**, upload unlabeled
images, then choose semantic cluster count and run semantic grouping. The
report records cluster membership and cosine distances, not human labels.
Review images before confirming any class label. The grayscale K-means option
remains available as a lightweight fallback when the sidecar is offline.

The API protocol is `GET /health`, `POST /embed` (raw image bytes), and
`POST /text-embed` (`{"texts":["a red car", "a brown dog"]}`). The text route
uses the model's official tokenizer and `encode_text`, returning normalized
512-dimensional vectors. Hana compares image and text vectors using cosine
similarity. Scores are relative rankings for the supplied candidate descriptions,
not calibrated probabilities or verified labels. This supports candidate
classification and retrieval workflows, but does not itself invent a complete
set of labels or guarantee object recognition.

The Image Lab **Image–Text Matching** form accepts one inbox image path and up
to 64 candidate descriptions (one per line), then ranks those descriptions.
