# The app

The LesNet website is an app for a phone or a computer. The page finds the spot, judges light and focus, draws every
picture layer and keeps the tracker. The server does one thing: it scores a small square cut from the photo.

**Research and triage tool, not a diagnostic device.** Nobody has run a clinical trial of it.

## What it does

1. **Scan.** The camera view checks light, focus and steadiness, finds the spot, and says what to change. When all
   is well it takes six frames by itself. Photos from the gallery work too.
2. **Refuse.** Bare skin, everyday objects and photos of a screen are turned away with a reason.
3. **Check.** The server scores the photo with two detectors, one for any skin cancer or pre-cancer and one for melanoma alone. If
   either passes its cut-off, the advice is to see a doctor. Six conditions are ranked by likeness.
4. **Look closer.** "Enhanced" merges the frames to remove glare, evens the light and lifts detail. The 3D,
   pigment, blood and focus layers come from the same pixels. Nothing is generated, and the score always uses the
   original photo.
5. **Track.** Spots are pinned to a body map per person and compared date to date. They are stored in the
   browser's own database, with a backup file for moving or keeping them.

It installs from the browser's menu. With no connection the page and the tracker still open; checking a new photo
needs the server.

## Where photos go

| | Leaves the device? | Kept? |
|---|---|---|
| The photo you take or choose | No | Only if you track the spot, in this browser |
| A 256 × 256 square around the spot | Yes, to `POST /check` as bare pixels, with no file name, date, place or camera details | No. It is scored in memory and dropped, never written to disk or a log |
| Tracked spots, names, body map | No | In this browser until you delete them |

While the camera is open, one such square is sent every few seconds when a spot is in view, so that a screen or an
object can be refused before you take the photo. Nothing is sent before you open the camera, pick a photo or try a
sample. The page's Content-Security-Policy only allows connections back to this site, so the browser itself stops a
photo going anywhere else. As with any website, the host sees the visitor's network address.

## How good it is

Heads and cut-offs were fitted on phone photos (PAD-UFES-20) and dermoscopy. The two test sets:

| Photos | Cancers flagged | Melanomas flagged | Harmless spots left alone |
|---|---|---|---|
| Phone photos like the training set, unseen patients (2,298) | 96% | 87% | 42% |
| Clinic close-ups from another team, MILK10k (1,405) | 89% | **58%** (77 melanomas) | 44% |

The second row is the one to believe for a new user, and missing 4 melanomas in 10 is why the calm result says it
is not an all-clear. The named condition is right 57% of the time, and is in the top three 90% of the time.

### Against other encoders

Each encoder was frozen and given the same linear heads, the same training photos and the same test photos.
Figures are for the outside set, except the last two columns.

| Encoder | Params (M) | AUC, cancer | AUC, melanoma | Cancers flagged | Melanomas flagged | Harmless left alone | AUC, phone | AUC, dermoscopy |
|---|---|---|---|---|---|---|---|---|
| PE-Core Small | 23.6 | **.805** | **.785** | .966 | .831 | .258 | .965 | .975 |
| SigLIP 2 Base | 92.9 | .803 | .743 | .984 | .909 | .124 | .971 | .977 |
| PE-Core Tiny | 6.0 | .799 | .739 | .972 | .909 | .197 | .957 | .972 |
| EfficientNetV2-S | 20.2 | .788 | .714 | .961 | .818 | .268 | .947 | .971 |
| **DINOv2 Small (LesNet)** | 21.6 | .758 | .627 | .906 | .675 | .353 | .875 | .947 |
| ResNet-50 | 23.5 | .756 | .686 | .929 | .753 | .405 | .904 | .962 |

LesNet's row is refitted for a like-for-like comparison, so it differs a little from the shipped heads. With 77
melanomas, gaps under about ten points could be chance. PE-Core Small is the likely next encoder: it is about the
same size and its weights are Apache-2.0. MILK10k is CC BY-NC and was used only for testing.

The gate, on held-out images: bare skin refused 90%, objects 95%, screens 96% (simulated), real spots accepted 98%.

## Speed and memory

The demo runs on Render's free plan: a tenth of a processor, 512 MB, and it sleeps after 15 idle minutes.

- `lesnet/serve.py` answers with the page after about 0.2 s of processor time. The full web framework needs 0.7 s, so
  it is loaded only if something asks for `/predict`.
- The page asks for the model as soon as it opens, about 0.6 s of processor time, while the visitor is still lining up
  a photo. Loading it any earlier would hold up the page.
- A returning visitor gets the page from their own device at once, even while the server is asleep.
- A first visit downloads about 0.4 MB. Scoring takes a fifth of a second on a desktop processor and a little over a
  second on the free plan. One photo is scored at a time, eight may wait, and the app quietly asks again after that.
- Measured on a PC, the server peaked at 333 MB with the checker and a 12-megapixel `/predict` in the same process, which share one copy
  of the encoder. In desktop Chrome the page peaked at 259 MB during a scan, a check and the result.

## The Android app

`android/` holds an app for Android 8 and later. It has the same screens as the website, but the phone scores the
photo. The app has no permission to use the internet, so Android itself stops a photo leaving the phone, and it works
with no signal. It asks for the camera and nothing else, and its data is left out of cloud backups.

- **Same answers.** The app runs the same model through ONNX Runtime. A unit test compares it with the website on the
  eight sample photos: the scores agree to within 0.015.
- **The AI chip (NPU).** The app starts on the processor. Once, while the phone is idle, it tries the AI chip through
  Android's neural networks interface, and keeps it only if the answers match and it is at least a fifth faster. If a
  faulty driver crashes the app during that trial, the next start stays on the processor for good. The chip gets its
  own copy of the model's steps (`lesnet/models/npu.py`): that interface lacks three of them, which would otherwise cut
  the model into 49 pieces. **This has only run in an emulator, which has no such chip,** so its speed on a real phone is
  unknown.
- **Memory.** In the emulator the app peaked at 342 MB, during that one trial.
- **Size.** About 83 MB to install, of which 43 MB is the model. It unpacks the model once, which takes another 87 MB.

```bash
python -m commands.build_phone_app              # puts the screens and the released model into the project
cd android
./gradlew testDebugUnitTest assembleDebug       # needs JDK 17 and the Android SDK, version 35
```

The app is built by hand for now and isn't in a store. An iPhone version needs a Mac and an Apple developer account.

## Files

| Where | What |
|---|---|
| `lesnet/static/app/app.js` | screens, scanner, tracker, motion |
| `lesnet/static/app/engine.js` | worker: asks the checker, combines photos, screen-grid check, Enhanced view |
| `lesnet/static/app/sw.js` | instant start and offline page |
| `lesnet/spot.py` | the checker: `GET /ready` wakes the model, `POST /check` scores one photo |
| `lesnet/views/app.py` | the page, the manifest and the checker in the web framework (`development.ini`) |
| `lesnet/site.py` | writes the site as plain files, with its security headers and cache rules |
| `lesnet/serve.py` | the quick server for those files (`production.ini`, the Dockerfile) |
| `lesnet/models/bundle.py` | fetches a released model bundle on first use |
| `commands/build_phone_app.py` | fills the Android project with the screens, the model and the test answers |
| `lesnet/models/npu.py` | rewrites the encoder in steps that a phone's AI chip knows |
| `android/…/Checker.kt` | the checker again, for the phone; it must follow `lesnet/spot.py` step for step |
| `android/…/Brain.kt` | runs the encoder, and decides between the processor and the AI chip |
| `android/…/MainActivity.kt` | shows the screens and answers their questions; camera, photo picker, backups |

### Running it

```bash
pserve development.ini --reload                 # through the framework, reloads as you edit

python -m commands.build_site --out www         # as the live demo runs it
python -m lesnet.serve www
```

`render.yaml` describes an optional second set-up: the same files on Render's free static hosting, which never sleeps,
sending photos to the server above. Nothing uses it until a Blueprint is created from it.

### Releasing a new model

1. Fit `heads.json` for the encoder: scoring lines, cut-offs, the photo gate and the "same spot" threshold.
2. Pack it as `lesnet-spot-N.tar.gz`, holding one folder `spot-N`, and attach it to a release.
3. Change `SPOT_VERSION` and `SPOT_URL` in `lesnet/config/model.py`. The app receives the cut-offs from the server, so
   the two can never disagree.
4. Measure it again, then update the figures in `app.js` and here.

The script that fitted the current `heads.json` was exploratory and is not in the repository yet.
