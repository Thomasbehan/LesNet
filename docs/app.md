# The app

The LesNet website is an app for a phone or a computer. The page finds the spot, judges light and focus, draws every
picture layer and keeps the tracker. The server does one thing: it scores a small square cut from the photo.

**Research and triage tool, not a diagnostic device.** Nobody has run a clinical trial of it.

## What it does

1. **Scan.** The camera picks its lens, zooms to the spot, checks light, focus and steadiness, and says what to
   change. When all is well it takes the photo by itself. Photos from the gallery work too.
2. **Refuse.** Bare skin, everyday objects and photos of a screen are turned away with a reason.
3. **Check.** The server scores the photo twice over, once for any skin cancer or pre-cancer and once for melanoma
   alone. If either passes its cut-off, the advice is to see a doctor. Six conditions are ranked by likeness.
4. **Look closer.** "Enhanced" merges the frames to remove glare, evens the light and lifts detail. The 3D,
   pigment, blood and focus layers come from the same pixels. Nothing is generated, and the score always uses the
   original photo.
5. **Track.** Spots are pinned to a body map per person and compared date to date. They are stored in the
   browser's own database, with a backup file for moving or keeping them. No change in size is given; see below.
   A save waits until the photo is on the disk. If a record is damaged all the same, by a phone losing power for example, the
   others still open and the app says one was lost.
6. **Come back.** The Android app sends a reminder at ten in the morning on the day a spot is due, and sets it again
   after a restart. The website offers a calendar file, because reminding a phone reliably would need a server that keeps a
   list of people. Neither says whose spot it is or where. The calendar file hasn't been tried on a real iPhone.
7. **Show a doctor.** One plain page with the photos as taken, their dates, where each spot is, what was noticed and
   what LesNet said. It is made on the device, to print, save as a PDF or copy as text.

### Why it doesn't say whether a spot grew

Until 23 December 2026 the app compared the width of the spot in two photos. That was wrong: each photo is zoomed to about
three times the spot's width, so real growth mostly cancelled out and a growing spot could be called "about the same width". The
figure has been taken out, and the app says to measure with a ruler.

We tried a fairer way: lining two photos up by the pores, creases and freckles around the spot, then measuring. The pass marks
were written before the result, the limits were set on half of 407 pairs of repeat photos of one spot (PAD-UFES-20, CC BY 4.0),
and each idea was then tested once on the other half. Growth was added by computer. On that half, 14 of 203 pairs got a figure and none of
those was wrongly called changed. But of 17 spots made 30% or 60% wider that got a figure, 2 were called about the same, over
the limit of one in ten. Showing the lined-up photos without a figure failed as well: 4 of 20 grown spots looked less than
half as grown as they were. So it isn't in the app.

It installs from the browser's menu. With no connection the page and the tracker still open; checking a new photo
needs the server.

### The camera

Every phone allows a web page something different, so the app asks for each thing only where the phone offers it.

- **Lens.** Android browsers open the back camera with the highest number, which on many phones is a wide lens that
  can't focus. The app opens the main one and stays on it. A browser is only sure of one camera at a time, so the app
  can't watch them all at once. If the main one can't get a spot sharp after three tries, the app tries every back
  camera on that spot, once, holding the picture still meanwhile, and keeps the best for good. A button changes lens,
  another turns to the front camera. An iPhone chooses its own.
- **Zoom.** The app asks for just under 2×. At 2× many phones change to their telephoto lens by themselves, which can't
  focus this close, and then change back.
- **Distance.** Most phones can't focus nearer than 10 to 15 cm. The app asks for that distance, zooms in by itself and
  centres the spot. Tap to focus on something else; pinch to zoom.
- **Focus.** The phone's own autofocus follows the spot, and the app leaves it alone while that works. After two seconds
  of blur it asks the phone to focus again, then steps the lens through close range and stops where the skin is
  sharpest. As soon as that blurs, autofocus takes over again. An iPhone gives a page no control of focus, so there it
  asks you to move.
- **Photos taken for you.** Only the first, and only when the checker has just seen a skin spot and the picture has been
  sharp and steady for six looks in a row. After that you press. The last second of frames is always in memory, so the
  photo is the sharpest and steadiest of them, with no wait. Press while it's blurred and the app gives the phone up to
  a second to focus, then asks you to move back. Press again and it takes the photo anyway.
- **Light.** On Auto the app takes the same spot again with the light on, and once darker if there was glare. The
  ordinary photo is kept unless another is clearly better, because the network hasn't been tested on one spot lit both
  ways. In the dark the light comes on by itself. The front camera has none, so there the screen turns white.
- **Sharpness.** Fine detail is compared with coarser detail, with camera grain taken off, at two sizes, and has to be
  stronger than grain alone. On 110 clinic photos, with and without added grain, 85% of the photos as they came pass.
  So do 10% of copies blurred a little (2 pixels of 512) and none blurred 3 pixels or more. Before 23 December 2026 a
  looser limit applied after two tries, and let through 72% and 25% of those.

This was built and tested on simulated phones and Android's emulator. **It hasn't been measured on a range of real
phones yet.**

### The pigment view

It splits each point's darkness into shade, brown pigment and blood by colour. Dense or deep pigment looks grey, blue
or black, so colour alone would call it shade. Darkness that light can't explain is therefore counted as pigment too:
shadows and skin creases run on to the edge of the photo, while a dark spot is an island in lighter skin.

It was measured on 265 openly licensed clinic photos that played no part in its design. Of 85 dark moles, melanomas and
other dark spots, 83 are painted darker than the skin around them; by colour alone it was 34. The other two are a red
lump and a purple spot. Pink and red spots look as they did, and so does skin in shadow.

It has three limits. Pen ink counts as pigment. So does a deep shadow that lies wholly inside the photo, such as a pit.
A dark spot that touches the edge of the photo can still look pale, because it can't be told from a shadow.

The blood view shows redness only, so a black spot looks pale there.

### Languages

The app speaks English, German, Spanish, French, Italian and Brazilian Portuguese. It follows the browser or phone, and a
menu on the first screen changes it. Each language is one file, `words-xx.js`, that pairs every English text with its
translation. The screens themselves are written once, in English, and `words.js` swaps the text as it appears. A text with
no translation stays in English.

**The translations were made by computer, and no doctor or native speaker has checked them.** The app says so under the menu.
As a check, 99 lines that matter for safety were put back into English by a separate computer pass that wasn't shown the
original. It found no reversed advice, but it did find lines that were vague, too soft or clumsy. Between 28 and 47 texts in
each language were rewritten, and a second blind pass over those found nothing that changes the advice. The few
sentences about growth on a tracked spot were written after that and haven't been through it. None of this is a substitute for
a doctor who speaks the language. Corrections are welcome: change the line in `words-xx.js` and open a pull request.

If you change an English text, change its key in all five files too. `tests/test_app_words.py` fails until you do.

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

**The lock.** My spots can be locked. The Android app uses the phone's own screen lock. The website uses a passcode, and
then a fingerprint or face if the device has one. It shuts again after a minute out of sight, and reminders keep working.
It keeps out someone who picks up an unlocked phone. The photos aren't encrypted, so it wouldn't stop an expert with a
copy of the browser's files. A forgotten passcode can't be reset; erasing the spots is the only way past it.

## How good it is

The app runs LesNet's own network. How it was built, tested and compared is in [own-model.md](own-model.md).

| Photos | Cancers flagged | Melanomas flagged | Harmless spots left alone |
|---|---|---|---|
| Clinic close-ups from a team it never learned from, MILK10k (3,835) | 98% | **88%** (373 melanomas) | 30% |
| People it had never seen, from hospitals it learned from (1,998) | 98% | 98% (129 melanomas) | 33% |

On a flagged spot the app lists what needs ruling out first, and only then what else it looks like. Listed by likeness
alone, 56% of the 373 melanomas in the first row led with a harmless name such as "Common mole", and 44% did so while
flagged. (`sort` in `report.js`; `test_app_report.py` holds it to this.)

The first row is the one to believe for a new user. Missing 1 melanoma in 8 is why the calm result says it is not an
all-clear, and flagging 7 harmless spots in 10 is why the warning says many harmless spots get it too. The named condition
is right 54% of the time, and is in the top three 91% of the time.

Version 5.2, on the same 3,835 photos, flagged 85% of cancers and 48% of melanomas and left 58% of harmless spots alone. The
new network raises more alarms, but that isn't where most of the gain comes from: with both set to leave 58% alone, it
flags 64% of the melanomas.

### Against other encoders

These were measured earlier, on small preview copies of 1,405 other MILK10k photos. Every encoder but the first was left as
released and given the same linear heads.

| Encoder | Params (M) | AUC, cancer | AUC, melanoma | Cancers flagged | Melanomas flagged | Harmless left alone |
|---|---|---|---|---|---|---|
| **LesNet 5.3, trained end to end** | 22.3 | **.825** | .756 | .959 | .831 | .252 |
| PE-Core Small | 23.6 | .805 | **.785** | .966 | .831 | .258 |
| SigLIP 2 Base | 92.9 | .803 | .743 | .984 | .909 | .124 |
| PE-Core Tiny | 6.0 | .799 | .739 | .972 | .909 | .197 |
| EfficientNetV2-S | 20.2 | .788 | .714 | .961 | .818 | .268 |
| DINOv2 Small (LesNet 5.2) | 21.6 | .758 | .627 | .906 | .675 | .353 |
| ResNet-50 | 23.5 | .756 | .686 | .929 | .753 | .405 |

With 77 melanomas, gaps under about ten points could be chance, so this table can't separate LesNet 5.3 from the encoder
it started from. The larger test can: there it is ahead by 2.5 points on cancer and 5.3 on melanoma. MILK10k is CC BY-NC
and was used only for testing.

The gate, on hospitals it had not seen: bare skin refused 98%, objects 99%, screens 77% (simulated), real spots accepted 97%
at the worst hospital and 99.9% in the final test.

## Speed and memory

The demo runs on Render's free plan: a tenth of a processor, 512 MB, and it sleeps after 15 idle minutes.

- `lesnet/serve.py` answers with the page after about 0.2 s of processor time. The full web framework needs 0.7 s, so
  it is loaded only if something asks for `/predict`.
- The page asks for the model as soon as it opens, about 0.6 s of processor time, while the visitor is still lining up
  a photo. Loading it any earlier would hold up the page.
- A returning visitor gets the page from their own device at once, even while the server is asleep.
- A first visit downloads about 0.4 MB. Scoring takes a fifth of a second on a desktop processor and a little over a
  second on the free plan. One photo is scored at a time, eight may wait, and the app quietly asks again after that.
- Measured on a PC, the server peaked at 207 MB scoring photos for the app, and 279 MB with a 12-megapixel `/predict` in
  the same process. Both use one copy of the network. In desktop Chrome the page peaked at 259 MB during a scan, a check and the result.

## The Android app

`android/` holds an app for Android 8 and later. It has the same screens as the website, but the phone scores the
photo. The app has no permission to use the internet, so Android itself stops a photo leaving the phone, and it works
with no signal. It asks for the camera and, when the first spot is saved, for leave to send reminders. Its data is left
out of cloud backups.

- **Same answers.** The app runs the same model through ONNX Runtime. A unit test compares it with the website on the
  eight sample photos: the scores agree to within 0.001.
- **The AI chip (NPU).** The app starts on the processor. Once, while the phone is idle, it tries the AI chip through
  Android's neural networks interface, and keeps it only if the answers match and it is at least a fifth faster. If a
  faulty driver crashes the app during that trial, the next start stays on the processor for good. The chip gets its
  own copy of the model's steps (`lesnet/models/npu.py`): that interface lacks some of them, which would otherwise cut
  the model into 41 pieces. **This has only run in an emulator, which has no such chip,** so its speed on a real phone is
  unknown.
- **Memory.** In the emulator, version 5.3 settles at about 260 MB, plus 150 MB for the screens, which Android runs in a
  process of their own. During that one trial the first figure peaks at about 450 MB, so the two together briefly pass
  512 MB.
- **No connection needed.** Version 5.3 was tried in the emulator in flight mode, from its first start: all three
  samples gave the same advice as the website.
- **Size.** About 87 MB to install, of which 47 MB is the model. It unpacks the model once, which takes another 87 MB.

```bash
python -m commands.build_phone_app              # puts the screens and the released model into the project
cd android
./gradlew testDebugUnitTest assembleDebug       # needs JDK 17 and the Android SDK, version 35
./gradlew assembleRelease                       # the APK that goes on a release, for ARM phones only
./gradlew assembleRelease -Ppreview             # a trial copy, "LesNet preview", that sits beside the released app
```

The app is built by hand for now and isn't in a store. Each release carries it as `LesNet-X.Y.Z.apk`. Its version comes
from `setup.py`.

**Signing.** Android only installs an update that is signed with the same key as the app already on the phone. Set
`LESNET_KEYSTORE` (the key file's full path, with a key named `lesnet`) and `LESNET_KEYSTORE_PASSWORD` to sign with a
lasting key. Every published APK must use LesNet's own, whose certificate has this SHA-256 fingerprint:

`3e047a02b3ff3fb9ba48e844ece56bf437a6618b6eda601346883be054d71872`

`apksigner verify --print-certs LesNet-X.Y.Z.apk` shows it. Without the two settings a release build uses the debug key of
the computer it was built on. Don't publish that one: moving from it to another key means backing up the spots, removing
the app and installing it again. An iPhone version needs a Mac and an Apple developer account.

## Files

| Where | What |
|---|---|
| `lesnet/static/app/app.js` | screens, scanner, tracker, motion |
| `lesnet/static/app/words.js` | picks the language and swaps the text; `words-de.js`, `-es`, `-fr`, `-it` and `-pt` hold the translations |
| `lesnet/static/app/store.js` | the tracker's storage on the device |
| `lesnet/static/app/lock.js` | the lock on My spots |
| `lesnet/static/app/report.js` | the summary for a doctor, as a page and as text |
| `lesnet/static/app/remind.js` | when each spot is due another look, and the calendar file that says so |
| `lesnet/static/app/camera.js` | the camera: which lens, focus, light, sharpness, and the last second of frames |
| `lesnet/static/app/engine.js` | worker: asks the checker, combines photos, screen-grid check, Enhanced, Pigment, Blood |
| `lesnet/static/app/sw.js` | instant start and offline page |
| `lesnet/spot.py` | the checker: `GET /ready` wakes the model, `POST /check` scores one photo |
| `lesnet/views/app.py` | the page, the manifest and the checker in the web framework (`development.ini`) |
| `lesnet/site.py` | writes the site as plain files, with its security headers and cache rules |
| `lesnet/serve.py` | the quick server for those files (`production.ini`, the Dockerfile) |
| `lesnet/spotnet/` | builds the network: photos, training, tests, cut-offs and the gate ([own-model.md](own-model.md)) |
| `lesnet/models/bundle.py` | fetches a released model bundle on first use |
| `commands/build_phone_app.py` | fills the Android project with the screens, the model and the test answers |
| `lesnet/models/npu.py` | rewrites the network in steps that a phone's AI chip knows |
| `android/…/Checker.kt` | the checker again, for the phone; it must follow `lesnet/spot.py` step for step |
| `android/…/Brain.kt` | runs the network, and decides between the processor and the AI chip |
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

1. Build it with `commands/build_spot_network.py`. That writes the network and `heads.json`: the cut-offs, the photo gate
   and the "same spot" threshold.
2. Pack it as `lesnet-spot-N.tar.gz`, holding one folder `spot-N`, and attach it to a release.
3. Change `SPOT_VERSION` and `SPOT_URL` in `lesnet/config/model.py`. The app receives the cut-offs from the server, so
   the two can never disagree.
4. Measure it again, then update the figures in `app.js`, `own-model.md` and here.
5. Build the APK as above and attach it to the same release.
