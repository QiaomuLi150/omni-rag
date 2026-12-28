# Demonstration recording

![The demonstration in seven steps](demo.gif)

[Repository home](../../README.md) · [Demonstration guide](../DEMONSTRATION_GUIDE.md)

## What it shows

Screenshots of the Streamlit page [ui/prototype.py](../../ui/prototype.py), taken on 2026-12-28 from build `be92964`
while it answered with real models. The files it searched were generated, apart from three short voice recordings by the
author. It is a sequence of screenshots, not a screen recording.

- **Result:** 7 of the 8 cases sent through the page had the expected shape. The video case failed: its words are
  right, but it cites 16–26 s, where the sign is green. The sign is red from 80 to 100 s.
- **Not shown:** the eighth case, an invalid attachment refused before any model call.
- **Ingestion is described on a card, not shown.** The demonstration script built the five corpora through the API.
- **Only one case uses supplied media,** an attached image asked together with a stored text corpus. No case that uses
  an attachment alone was captured.
- Replies were read by an AI assistant, not a person. This is not an accuracy measurement.

## What was changed

- The sidebar and page margins were cropped off, which removes a local address. Nothing inside the page was edited.
- The animation shows part of each page at a time, pans between parts, and leaves out waiting time.
- The dark or red bar above the page, and the full dark cards, were added. They are not part of the application.

## Screenshots

The checksum is of the uncropped original, which is kept privately with the run records.

| Case | Screenshot | SHA-256 of the original |
|---|---|---|
| Stored text | [text.png](stills/text.png) | `79998eb52002c68e4b1193ce05ff8b8614664d312a0610f98d91028f33c12432` |
| Stored page images | [page.png](stills/page.png) | `6feee9aa3d196cb453ed2691efb7a20be3a641ace1a3f35c52a5369e31560b7a` |
| Attached image and stored text | [text_image.png](stills/text_image.png) | `73909f2741cff73e5425e8a593bac0e52b2a31699e08b27273e688bac119bb1a` |
| Stored speech | [speech.png](stills/speech.png) | `eee681245f3be21958ca322a407ab29249ac82710a49efae8dc795c81bb3314a` |
| Stored sound | [sound.png](stills/sound.png) | `c8a94a0e3e14198bbeda20fa5c84a12110c399ee5ee90bc882ab3630d6e183ab` |
| Stored video, **wrong time range cited** | [video.png](stills/video.png) | `d2e935f6f16b090dca8ff8a272fe1c8d4530be69d7223a69ee2e113e6c23d41e` |
| Question the corpus cannot answer | [no_evidence.png](stills/no_evidence.png) | `2666190b890088163027d8201db5c9c7ae09fccd85ac46be968d781805cfce2d` |

In the speech screenshot the transcript of `visitors.wav` reads "north desk", while the sentence to be read out says
"front desk". In the sound screenshot a generated hum was transcribed as "And", which is a recognition error.

## Rebuild

`python docs/demo/make_demo.py` redraws `demo.gif` from the screenshots. It needs Pillow, and the Inter or DejaVu fonts.
The repository's social preview is drawn with the banner, by [`docs/assets/make_banner.py`](../assets/make_banner.py).
