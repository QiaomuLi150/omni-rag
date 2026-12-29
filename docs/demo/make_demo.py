"""Draw demo.gif from the page screenshots in stills/.

    python docs/demo/make_demo.py        # needs Pillow, and Inter or the DejaVu fonts

A still is shown as it is: the script only chooses which part is in view and pans between two parts.  Every word
it adds is in the dark caption bar above the page, or on a full card that shows no page.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
# Inter matches the banner and the social preview; DejaVu Sans is the fallback where Inter is not installed.
INTER = Path("/usr/share/fonts/opentype/inter")
DEJAVU = Path("/usr/share/fonts/truetype/dejavu")
WIDTH, BAR, VIEW = 1010, 96, 600
# caption bar in GitHub's dark grey; Okabe-Ito sky blue and vermilion, as in the figures and the banner
INK, MUTED, PAPER, BLUE, RED = "#1f2328", "#9198a1", "#ffffff", "#56b4e9", "#d55e00"
TOP = 60  # rows cut from the top of each screenshot

# still, source of the evidence, [(first row in view, seconds, caption, is it a failure)]
SCENES = [
    ("text", "STORED CORPUS · TEXT", [
        (610, 3.5, "A cited answer from two maintenance notes", False),
        (1545, 3.0, "Every passage sent to the model is listed", False)]),
    ("page", "STORED CORPUS · PAGE IMAGES", [
        (610, 3.5, "Read from a page image; page 2 is reported as withheld", False),
        (1500, 3.0, "Citation to page 1, the only page sent to the model", False)]),
    ("text_image", "ATTACHED IMAGE + STORED TEXT", [
        (440, 3.0, "Supplied media: a label picture, asked with a text corpus", False),
        (1065, 3.0, "The label names the pump; the stored note has the interval", False)]),
    ("speech", "STORED CORPUS · SPEECH", [
        (680, 3.5, "The answer comes from one of three recordings", False),
        (1762, 4.0, "Cites dock.wav, 2.4–5.2 s; no other audio was sent", False)]),
    ("sound", "STORED CORPUS · SOUND", [
        (680, 3.0, "Finds a sound that has no words in it", False),
        (1785, 3.0, "Cites alarm.wav, 0.0–6.0 s", False)]),
    ("video", "STORED CORPUS · VIDEO", [
        (680, 3.5, "The words are right: the red sign says GATE CLOSED", False),
        (1610, 5.5, "WRONG CITATION: 16–26 s shows the green sign; red is 80–100 s", True)]),
    ("no_evidence", "STORED CORPUS · NO EVIDENCE", [
        (610, 3.0, "Declines: no answer model was called, nothing is cited", False)]),
]


def font(size, bold=False):
    if INTER.is_dir():
        return ImageFont.truetype(str(INTER / ("Inter-SemiBold.otf" if bold else "Inter-Regular.otf")), size)
    return ImageFont.truetype(str(DEJAVU / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def page(scene, row, caption, failure, number):
    name, source, _ = scene
    still = Image.open(HERE / "stills" / f"{name}.png").convert("RGB")
    frame = Image.new("RGB", (WIDTH, BAR + VIEW), PAPER)
    frame.paste(still.crop((0, row - TOP, WIDTH, row - TOP + VIEW)), (0, BAR))
    draw = ImageDraw.Draw(frame)
    draw.rectangle((0, 0, WIDTH, BAR - 1), fill=RED if failure else INK)
    draw.text((24, 16), source, font=font(15, True), fill="#ffffff" if failure else BLUE)
    draw.text((WIDTH - 24, 16), f"{number} / {len(SCENES)}", font=font(15), fill="#ffffff" if failure else MUTED,
              anchor="ra")
    draw.text((24, 44), caption, font=font(27, True), fill="#ffffff")
    assert draw.textlength(caption, font=font(27, True)) <= WIDTH - 48, caption
    return frame


def card(title, lines, footer):
    frame = Image.new("RGB", (WIDTH, BAR + VIEW), INK)
    draw = ImageDraw.Draw(frame)
    draw.rectangle((0, 0, WIDTH, 6), fill=BLUE)
    draw.text((60, 90), title, font=font(40, True), fill="#ffffff")
    for i, (left, right) in enumerate(lines):
        y = 200 + 62 * i
        draw.text((60, y), left, font=font(22, True), fill=BLUE)
        draw.text((300, y), right, font=font(22), fill="#ffffff")
        assert 300 + draw.textlength(right, font=font(22)) <= WIDTH - 30, right
    draw.text((60, BAR + VIEW - 78), footer, font=font(17), fill=MUTED, spacing=8)
    return frame


def frames():
    for number, scene in enumerate(SCENES, 1):
        steps = scene[2]
        for i, (row, seconds, caption, failure) in enumerate(steps):
            if i:
                start = steps[i - 1][0]
                for t in (0.15, 0.5, 0.85):
                    yield page(scene, round(start + (row - start) * t), steps[i - 1][2], False, number), 60
            yield page(scene, row, caption, failure, number), round(seconds * 1000)
    yield card("The five stored corpora", [
        ("Text", "two short notes"),
        ("Page images", "a two-page PDF with no text layer"),
        ("Sound", "an alarm, a hum and a chime"),
        ("Speech", "three spoken sentences"),
        ("Video", "a 120 s clip of a changing sign"),
    ], "Generated files and short voice recordings, ingested first by a script through the API.\n"
       "Screenshots of one run on real models, 2026-12-28, build be92964. Waiting time is cut."), 4500
    yield card("What the run showed", [
        ("Worked", "text, page images, an attached image, speech, sound"),
        ("Declined", "a question the stored files cannot answer"),
        ("Failed", "video: right words, wrong time range cited"),
        ("Status", "research prototype; it missed some pre-set thresholds"),
    ], "A demonstration, not an accuracy measurement. Replies were read by an AI assistant, not a person.\n"
       "The counts behind every result are in the evaluation summary."), 4000


def main():
    images, times = zip(*frames())
    # one palette for the whole file, taken from the frames that stay on screen
    held = [im.resize((WIDTH // 2, (BAR + VIEW) // 2)) for im, ms in zip(images, times) if ms > 100]
    sheet = Image.new("RGB", (held[0].width, held[0].height * len(held)))
    for i, im in enumerate(held):
        sheet.paste(im, (0, i * im.height))
    palette = sheet.quantize(256, method=Image.Quantize.MEDIANCUT)
    flat = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    flat[0].save(HERE / "demo.gif", save_all=True, append_images=flat[1:], duration=list(times), loop=0, optimize=True)
    print(f"{len(images)} frames, {sum(times) / 1000:.1f} s, {(HERE / 'demo.gif').stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
