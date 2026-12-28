# ComfyUI local integration

Hana connects to an already running local ComfyUI instance. The adapter does
not install ComfyUI, download checkpoints, or send prompts/images to a cloud
provider.

## Start ComfyUI

1. Install ComfyUI and the image-generation checkpoint(s) you are licensed to
   use, following the official ComfyUI installation instructions.
2. Start ComfyUI with its normal local server on `127.0.0.1:8188`.
3. Open ComfyUI and create a text-to-image or image-to-image workflow.
4. Export the workflow in **API format**. The normal UI workflow JSON is not
   the API graph Hana expects.

## Connect Hana

Hana defaults to `http://127.0.0.1:8188`. If ComfyUI uses another local port:

```powershell
$env:HANA_COMFYUI_URL = "http://127.0.0.1:8188"
```

Restart Hana after setting the variable. Image Lab should show ComfyUI as
online when `GET /system_stats` succeeds.

## Text-to-image

Paste the API-format JSON in Image Lab. To override a prompt or seed, enter the
node ID and input key from that exported workflow. If no override is needed,
leave those fields blank and the workflow's own values are preserved.

## Image-to-image / reference editing

Select a reference image, enter the `LoadImage` node ID from the API workflow,
and keep its input key as `image` unless the workflow uses another key. Hana
uploads the reference to the local ComfyUI `/upload/image` endpoint, patches
that workflow input, and queues it through `/prompt`.

## Automatic multi-reference retrieval with MobileCLIP

First build the image memory by running `POST /api/images/mobileclip/cluster`.
Then, in Image Lab's ComfyUI form, enter:

- **Reference query**: a natural-language description of the visual topic or style.
- **Reference count**: 1–8 images to retrieve.
- **LoadImage node IDs**: one node ID per reference, comma-separated, in the order they will be filled.

Hana embeds the query with the local MobileCLIP-S0 sidecar and selects images
using maximal marginal relevance (MMR). It balances query similarity against
visual redundancy with already selected images, plus a small penalty for
repeatedly selecting from the same semantic cluster. This avoids filling all
adapter slots with near-duplicates while retaining relevance to the topic.
Hana uploads selected references to local ComfyUI and patches each mapped
`LoadImage.inputs.image`. The job record includes source paths, query similarity,
selection rank and redundancy. These are relative ranking signals, not
calibrated probabilities or proof that references are interchangeable.

**Important:** multiple `LoadImage` nodes alone do not combine images in the
generation process. The API workflow must connect them to a compatible
multi-reference conditioning graph, such as IP-Adapter nodes or a custom graph
that combines image embeddings. Hana does not invent graph connections because
node layouts vary across ComfyUI installations and extensions. Export the full
graph in API format and map the node IDs correctly.

### Let Hana chain IP-Adapter nodes

For workflows whose API graph contains one compatible `IPAdapter*` node per
reference, the generation form can also receive:

- `multi_reference_graph.adapter_node_ids`: adapter node IDs, in the same order
  as `reference_node_ids`.
- `multi_reference_graph.sampler_node_id`: downstream sampler node (usually
  `KSampler`).
- `model_input_key` and `image_input_key`: defaults are `model` and `image`.
- `model_output_index`: defaults to `0`.
- `reference_roles`: optional role per reference: `subject`, `style`,
  `composition`, `color`, `detail`, or `general`.
- `adapter_weights`: optional explicit weight per reference (0.0–2.0); when
  supplied, these override role presets.
- `weight_input_key`: defaults to `weight` and must exist on each adapter node.

Hana preserves the original sampler model link, connects it to the first
IP-Adapter, chains each following adapter's model input to the previous
adapter's model output, connects each `LoadImage` output to its corresponding
adapter image input, then connects the final adapter output to the sampler.
Other IP-Adapter inputs (adapter weights, start/end, combine mode, embeds
scaling, etc.) remain exactly as defined in the supplied workflow. If roles are
provided and explicit weights are omitted, Hana applies these starting presets:
`subject` 1.00, `style` 0.72, `composition` 0.62, `color` 0.52, `detail` 0.42,
`general` 0.65. These are editable heuristics, not learned or universally
optimal values. The resolved role and weight are recorded in the job metadata.
When `reference_roles` is omitted, Hana asks the local MobileCLIP-S0 text
encoder to rank each selected image against role descriptions and assigns the
best relative match. A very small top-1/top-2 margin falls back to `general`.
This zero-shot role assignment is a heuristic ranking, not a verified semantic
label or calibrated confidence; inspect the job metadata and override roles or
weights when the distinction matters.
This is a model-chain pattern for compatible IPAdapter nodes; verify the node
schema and workflow in your installed IP-Adapter extension before queueing.

After queueing, use **Kiểm tra kết quả** to read the ComfyUI history. Completed
image outputs are copied to `reports/images/comfyui/outputs/` and served by
Hana's authenticated image route.

### Automatic generated-image evaluation

When Hana checks a completed job, it also asks the local MobileCLIP-S0 sidecar
to measure each saved output against the original prompt and the reference
images selected for that job. The job JSON stores the result under
`image_evaluations` (keyed by output filename), so subsequent status checks
reuse the saved evaluation instead of embedding the same images again.

Enter the positive prompt in Image Lab's **Prompt để đánh giá ảnh** field even
when the API workflow already contains its own prompt node. If this field is
empty, generation can still proceed, but semantic prompt evaluation is skipped;
Hana does not guess which `CLIPTextEncode` node is positive because workflows
can contain several positive and negative conditioning branches.

The report separates prompt-to-image cosine similarity from output-to-reference
similarities (mean and maximum). The prompt comparison uses at most its first
500 characters, matching the sidecar's text input limit. It also separates
comma-, semicolon- and newline-delimited prompt fragments (up to 12) and ranks
their image-text similarities from lowest to highest. This can reveal which
described fragment is relatively less represented than the others, but does
not prove that an object or attribute is present or absent. Failed or unavailable
MobileCLIP evaluation is recorded without discarding a valid ComfyUI output.
Reference evaluation processes at most the first 8 supplied reference paths;
the report records requested, valid and omitted reference counts.
When a reference has an inferred or explicitly configured role, the report also
groups output-to-reference similarities by `subject`, `style`, `composition`,
`color`, `detail` and `general`. Each role group reports its valid image count,
mean similarity and maximum similarity. A manually uploaded reference without
role metadata is grouped as `general`. Missing or failed embeddings are excluded
from the role averages; an absent role group means there was no valid score for
that role, not that the generated image failed that requirement.
These measurements are relative semantic signals only: they are not aesthetic
quality scores, probabilities, proof of character identity, or verification of
composition correctness. Structural checks (image validity, dimensions and
grayscale variance) remain separate from semantic measurements.

Only loopback hosts (`localhost`, `127.0.0.1`, `::1`) are accepted. This is a
local adapter, not a remote ComfyUI gateway. Model availability, custom nodes,
VRAM capacity, and workflow compatibility remain the responsibility of the
local ComfyUI installation.
