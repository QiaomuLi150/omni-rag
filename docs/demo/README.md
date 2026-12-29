# Demonstration recording

![The demonstration in seven steps](demo.gif)

[Repository home](../../README.md) · [Demonstration guide](../DEMONSTRATION_GUIDE.md)

## What it shows

Screenshots of the Streamlit page [ui/prototype.py](../../ui/prototype.py), taken on 2026-12-29 from build `2fd09c0`
while it answered with real models. The files it searched were generated, apart from three short voice recordings by the
author. It is a sequence of screenshots, not a screen recording.

- **Result:** 6 of the 7 cases sent through the page had the expected shape. The video case failed: its words are
  right, but it cites 0–10 s, where the sign is green. The sign is red from 80 to 100 s.
- **Not shown:** the two requests that are refused, an invalid attachment and a recording sent with a video. They were
  run by the script only. So was a first text request that failed because the text model's server was down
  ([details](../DEMONSTRATION_GUIDE.md)).
- An earlier run, on 2026-12-28 with the previous page design, gave the same results, except that its video answer cited
  16–26 s.
- **Ingestion is described on a card, not shown.** The demonstration script built the five corpora through the API.
- **Only one case uses supplied media,** an attached image asked together with a stored text corpus. No case that uses
  an attachment alone was captured.
- Replies were read by an AI assistant, not a person. This is not an accuracy measurement.

## What was changed

- The sidebar and the outer margins were cropped off, which removes a local address. Nothing inside the page was edited.
- The animation shows part of each page at a time, pans between parts, and leaves out waiting time.
- The dark or red bar above the page, and the full dark cards, were added. They are not part of the application.

## Screenshots

The checksum is of the uncropped original, which is kept privately with the run records.

| Case | Screenshot | SHA-256 of the original |
|---|---|---|
| Stored text | [text.png](stills/text.png) | `6c51729cf5d046c7dcddc7302a4f94847ef5e01cdb685f8221752ded75af6bb6` |
| Stored page images | [page.png](stills/page.png) | `bb883a5fa7a1e08ba8dfd92238722a2d2b6a0da2c9864f9a61107eae74872e56` |
| Attached image and stored text | [text_image.png](stills/text_image.png) | `a4ca653562f102ea01be642cf61dc0b866de302e9e80eccfbfdf4346aa7c715e` |
| Stored speech | [speech.png](stills/speech.png) | `089b73dbfa36bbedbdd621e35d1e794670399dc5fd25c758b5a84ba1e415e981` |
| Stored sound | [sound.png](stills/sound.png) | `f11b99cde5150fdeea07c96491849f41300b04b60cc5349a5960810397e60a67` |
| Stored video, **wrong time range cited** | [video.png](stills/video.png) | `8eb63739ed003cebee1ced9c6e58ed4b1070b6348ec74bf467aafdf27b514981` |
| Question the corpus cannot answer | [no_evidence.png](stills/no_evidence.png) | `752b5b51528716de7836a6fe88d4e54440d460b1df646d24cab16ed4a80ae64e` |

In the speech screenshot the transcript of `visitors.wav` reads "north desk", while the sentence to be read out says
"front desk". In the sound screenshot a generated hum was transcribed as "And", which is a recognition error.

## Rebuild

`python docs/demo/make_demo.py` redraws `demo.gif` from the screenshots. It needs Pillow, and the Inter or DejaVu fonts.
The repository's social preview is drawn with the banner, by [`docs/assets/make_banner.py`](../assets/make_banner.py).
