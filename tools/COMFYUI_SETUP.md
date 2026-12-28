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

After queueing, use **Kiểm tra kết quả** to read the ComfyUI history. Completed
image outputs are copied to `reports/images/comfyui/outputs/` and served by
Hana's authenticated image route.

Only loopback hosts (`localhost`, `127.0.0.1`, `::1`) are accepted. This is a
local adapter, not a remote ComfyUI gateway. Model availability, custom nodes,
VRAM capacity, and workflow compatibility remain the responsibility of the
local ComfyUI installation.
