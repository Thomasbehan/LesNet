# LesNet's own network

Until version 5.2 LesNet used an encoder that somebody else had trained on ordinary pictures, left it as it was, and
fitted straight lines on top. This one is trained for skin from end to end. One network of 22 million numbers now
answers the website, `/predict` and the Android app.

**Research and triage tool, not a diagnostic device.** Nobody has run a clinical trial of it.

## What is new, and what is not

The starting point is not ours: PE-Core Small, an open image encoder (Apache 2.0). It was the best of six small encoders
on phone photos from an unseen team ([figures](app.md#against-other-encoders)), so we began from it. The readout on top
is ours, and the encoder was then retrained with it.

- **A comparison inside the photo.** Each patch is judged by how it looks and by how it differs from a second summary
  of the photo. We built that summary to settle on plain skin, to take away each person's and camera's own colour. It
  doesn't: checked in December 2026 on 200 ordinary photos with one clear spot, it leans towards the spot itself in
  99%. Earlier versions of this page said the network finds plain skin, which was wrong. The scores here don't change.
- **The map is the reason.** The answer is a weighted sum of what each of 256 patches says. The Focus layer in the app
  is that sum taken apart, not a picture drawn afterwards to look convincing.
- **One tree.** Seven conditions share one answer, and "cancer" is always the sum of the cancers. The earlier version
  had separate lines that could contradict each other.

Parts like these exist in other work. What we can claim is a better result for this app, measured below, not a new kind
of network.

## The photos

62,560 openly licensed photos (CC-0 and CC-BY) of about 19,800 people, from the ISIC Archive: 40,330 through a
dermatoscope, 18,202 cut from whole-body photographs and 4,028 taken with ordinary cameras, which is what the app sees.
Photos licensed CC BY-NC were never trained on.

The archive has a trap. One hospital sends almost only harmless spots and another almost only cancers, so a network can
score well by recognising the hospital. `lesnet/spotnet/score.py` therefore compares a cancer only with harmless spots
from the same hospital, in the same kind of photo. A network that knows nothing but the hospital gets 50%.

## What helped and what did not

Trained on phone photos from one hospital and tested on hospitals it had never seen: 236 cancers, 78 of them melanomas,
and 131 harmless spots. The figure is how often a cancer is ranked above a harmless spot. A coin flip gets 50%.

| Version | Cancer | Melanoma |
|---|---|---|
| Version 5.2 | 78.0% | 75.9% |
| PE-Core Small left as it was, straight lines on top | 85.4% | 66.0% |
| PE-Core Small left as it was, our readout | 79.2% | 74.7% |
| Retrained, ordinary readout (two runs) | 86.0, 87.2% | 77.8, 78.0% |
| **Retrained, our readout (four runs)** | 87.4–88.7% | 79.3–83.3% |
| … without the comparison inside the photo | 87.9% | 81.7% |
| … without early layers | 86.1% | 78.2% |
| … without trading light between kinds of photo | 87.9% | 78.2% |

On cancer, most of the gain comes from a better encoder. On melanoma it comes from retraining it. Our readout adds a
little on top. Runs that differ only in the order of the photos vary by up to four points on melanoma, and the last three
rows are one run each, so they can't be told apart from the full version with any confidence.
Correcting for how common each condition is at each hospital, a textbook idea, made it worse and was dropped.

Averaging the weights of several runs into one network helped a little: 89.5% on cancer against 88.3% for the four runs
on their own, and the same on melanoma. It costs nothing in the app and takes out the luck of a single run, so the released
network is the average of three. Training twice as long made no difference we could tell from chance.

## The final test

MILK10k is one team's collection of clinic close-ups, licensed for non-commercial use, so nothing learned from it. The
rules were written down before the network had scored any of it: the headline is the 3,835 photos that had never taken
part in any choice (1,405 others had helped pick the starting encoder), and the network would be released only if it
flagged more melanomas than version 5.2 at the same rate of false alarms, by more than chance, and no fewer cancers. Every
photo went through the app's own checker.

| 3,199 cancers, 373 of them melanomas, 513 harmless | Version 5.2 | LesNet's own | Gap (95% range) |
|---|---|---|---|
| Cancer ranked above harmless | 77.8% | **84.0%** | +6.2 (4.5 to 8.1) |
| Melanoma ranked above harmless | 61.4% | **76.8%** | +15.4 (11.3 to 19.6) |
| Cancers flagged, both leaving 57.5% of harmless alone | 84.6% | 87.1% | +2.5 (−0.4 to 5.8) |
| Melanomas flagged, both leaving 57.5% of harmless alone | 47.7% | **64.3%** | +16.6 (9.9 to 23.1) |

**As released it is set to be more cautious than that.** It flags 98% of cancers and 88% of melanomas, and leaves only 30%
of harmless spots alone.

Was training our own worth it, or would the starting encoder have done as well? With the same photos to learn from and
straight lines on top, PE-Core Small reached 81.5% on cancer and 71.5% on melanoma. Ours is ahead by 2.5 points (1.1 to
3.9) and 5.3 points (2.4 to 8.3).

### What it is still bad at

- **It alarms a lot.** The cut-offs were meant to leave about half of harmless spots alone. One hospital had sent over a
  thousand very easy photos, which flattered that average. At the other hospitals, and in this test, it is about 30%.
  Moving the cut-offs back to version 5.2's rate would cost about a quarter of the melanomas it now flags.
- **One melanoma in eight is still missed**, and only 31% of them are named as melanoma first.
- **Darker skin.** 387 of the photos show the two darkest skin types. That is too few to vouch for, and the test photos
  don't record skin type at all.
- **Its first name can be falsely calming.** For 56% of the melanomas in the test the likeliest name was a harmless one.
  Half of the melanomas it flagged were like that, so the app puts what needs ruling out first on every flagged spot.
- **The right name comes first 54% of the time**, and is in the top three 91% of the time. Seborrheic keratosis is the
  worst, at 15%.
- **"Is this the same spot?"** got weaker: it notices about half of the mix-ups, where one of the trial networks noticed
  two thirds.
- Everyone in the test was already in a skin clinic. People at home will have more harmless spots and fewer cancers.

Version 5.2 was itself weaker than we had said. Its published 58% on melanoma was measured on small preview copies of these
photos. On sharp ones, which is what the app sends, it flagged 40% of the same melanomas. The new network barely changes
between the two (83% and 81%).

## Turning photos away

A small part refuses photos that are not of a spot. Its figures all come from hospitals it had not seen: at the worst of
them it refuses 3% of real spots. It refuses 98% of plain skin, 99% of everyday objects and 77% of photos of a screen, which
were simulated. An earlier version took any soft photo for a screen, and refused 14% of one hospital's. In the final test
it let 99.9% of the photos through.

The percentages shown beside each match are softened by 1.76, measured at hospitals the network had never seen. Without
that, "85%" was right about 65% of the time.

## Building it again

```bash
pip install -e ".[spot]"                                        # needs an NVIDIA card with 8 GB
python -m commands.build_spot_network photos                    # about 62,000 photos, a few GB
python -m commands.build_spot_network train NAME --seeds 0 1 2  # tested on hospitals it never saw
python -m commands.build_spot_network train fold0 --fold 0/3 --seeds 0 1 2     # and 1/3, 2/3: a third of people out
python -m commands.build_spot_network train final --final --seeds 0 1 2        # learns from everyone
python -m commands.build_spot_network ship final fold0 fold1 fold2 --new NAME --objects DIR --out models/spot/spot-N
```

The cut-offs come from the three networks that kept people out, never from the one that ships, which has seen everybody.
`--objects` is a folder of everyday pictures for the gate. We used 802 from Caltech 101 (CC BY 4.0).
The archive grows, so a later run will not find exactly the same photos.

## Whose photos these are

All through the [ISIC Archive](https://www.isic-archive.com). They were shrunk and cropped for training.

| Photos | Licence | Attribution, as the archive gives it |
|---|---|---|
| 24,552 | CC BY 4.0 | Memorial Sloan Kettering Cancer Center |
| 18,697 | CC0 | Anonymous |
| 9,033 | CC0 | Courtesy of ACEMID MIA |
| 5,037 | CC BY 4.0 | The University of Queensland Diamantina Institute, The University of Queensland, Dermatology Research Centre |
| 2,298 | CC BY 4.0 | Federal University of Espírito Santo (UFES) |
| 1,225 | CC BY 4.0 | Imperial College London |
| 687 | CC BY 4.0 | Hospital Italiano de Buenos Aires |
| 606 | CC0 | Memorial Sloan Kettering Cancer Center |
| 144 | CC BY 4.0 | Anonymous |
| 102 | CC BY 4.0 | Frazer Institute, The University of Queensland, Dermatology Research Centre |
| 75 | CC BY 4.0 | Sydney Melanoma Diagnostic Center at Royal Prince Alfred Hospital |
| 70 | CC BY 4.0 | Department of Dermatology, University of Athens, Andreas Syggros Hospital of Skin and Venereal Diseases, Alexander Stratigos, Konstantinos Liopyris |
| 27 | CC BY 4.0 | [MEL-SELF Trial](https://www.sydney.edu.au/medicine-health/our-research/research-centres/melself-project.html) |
| 7 | CC0 | Dr. Julien Anriot |

Tested on, never trained on: MILK10k, MILK study team (CC BY-NC 4.0). Everyday objects: Caltech 101 (CC BY 4.0). Starting
encoder: PE-Core Small, Meta (Apache 2.0).
