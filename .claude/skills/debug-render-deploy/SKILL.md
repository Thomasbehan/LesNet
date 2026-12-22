---
name: debug-render-deploy
description: Diagnose and fix the LesNet live demo deployment on Render (build failures, cold-start timeouts, 5xx on /predict). Use when the demo at lesnet.onrender.com is broken, a Render build fails, or deployment dependencies/Dockerfile need changing.
---

# Debugging the LesNet Render deployment

The live demo (`lesnet.onrender.com`) runs the **Dockerfile** at the repo root. The service has its own Docker command
set in the dashboard, `pserve production.ini`, which overrides the Dockerfile's `CMD`; both start `lesnet/serve.py` on
the plain files in `www/`. Render access is available through the project MCP server
(`.mcp.json` → `render`); run `/mcp` and authenticate if the tools aren't connected.

## Get the real evidence first

Do not guess from the code alone — pull the actual logs:

1. **Build logs** — did `pip install .`, the site build or a model download fail? A dead release address fails the
   build on purpose, so the old version stays up.
2. **Runtime logs** — a successful build with a failing app is almost always a missing dependency
   or a missing model artifact, and shows up on the first `/predict` rather than at boot.
3. **The distinction matters.** "Build failed" and "app 500s" have completely different causes;
   establish which one you have before changing anything.

## The failure modes seen so far

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError` on first `/predict`, boots fine | A serving dependency declared only in the optional `[jepa]` extra. The Dockerfile runs `pip install .` = **base requires only** | Add it to `requires` in `setup.py`, not to an extra |
| First request after a cold start times out | Model downloaded at runtime (`_ensure_jepa_model` pulls ~318 MB) | Bake the model into the image at build time |
| Slow wake or build OOM | Something heavy crept back into base `requires`, or into the imports of `lesnet/serve.py` | TensorFlow, scipy, sklearn and OpenCV belong in the `train` extra; `tests/test_site.py` guards the imports |
| App says "The checker is busy" | `/check` or `/ready` returned 503 | `/ready` in a browser; the log line `The spot checker is unavailable` holds the reason. Usually `ModelConfig.SPOT_URL` |
| 503 `model_unavailable` | Artifacts missing at `LESNET_JEPA_HOME` (default `models/jepa`) | Check the Dockerfile fetch step actually produced `models/jepa/<variant>/jepa_config.json` |
| `/predict` → **502 with an empty body**, log shows `Instance … restarted`; browser shows a JSON parse error | **OOM kill** (free plan = 512 MB). A full-res phone photo decoded + colour-corrected in float64 needs >1 GB; on top of medium's ~435 MB model it was killed on every real upload (Nov 2026) | `load_upload()` decodes at ≤256 px (JPEG `draft` + `thumbnail`) and the default variant is `small` (~165 MB). Reproduce with a 4032×3024 JPEG, never only a 256 px ISIC thumbnail |

## Which predictor the app loads

`lesnet/views/api.py` → `_get_predictor()`, in precedence order:

1. `LESNET_JEPA_ARTIFACTS` set → load that directory directly
2. otherwise (default) → JEPA family, variant `LESNET_JEPA_VARIANT` (default `small`), from
   `LESNET_JEPA_HOME` (default `models/jepa`), self-healing via `ModelConfig.JEPA_URLS`
3. `LESNET_USE_TF=1` → the legacy TensorFlow `TriagePredictor`

The JEPA path imports **onnxruntime**, never torch or TensorFlow.

## Always verify a Dockerfile change locally before pushing

Run the exact command from the Dockerfile, then load the predictor the way the container does —
with no environment overrides:

```bash
# the Dockerfile's build step: downloads ModelConfig.JEPA_URLS[small] and builds the predictor
LESNET_JEPA_HOME=/tmp/dc/models/jepa python -c "
from lesnet import spot; print(spot.desk.check(bytes(spot.PHOTO_BYTES))['kind'])
import lesnet.views.api as api; p = api._get_predictor(); print(api.JEPA_VARIANT, p.encoder.precision)"
test -f /tmp/dc/models/jepa/small/jepa_config.json
# then POST a full-size phone photo (not a 256 px thumbnail) and watch RSS stay well under 512 MB
```

A green CI run does **not** prove the deployment works: CI never builds the Dockerfile and never
installs base-only requires. That gap is exactly how the missing `onnxruntime` reached production.
