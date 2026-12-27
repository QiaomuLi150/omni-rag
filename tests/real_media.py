"""The smallest real recordings and videos, for tests that used to write a file header followed by zeros.

The gateway now opens an attachment before anything is done with it, so a fixture has to be media.
"""
import io

import av
import numpy as np


def _audio(container, codec: str, seconds: float) -> None:
    rate = 16000
    stream = container.add_stream(codec, rate=rate)
    stream.layout = "mono"
    frame = av.AudioFrame.from_ndarray(np.zeros((1, int(rate * seconds)), dtype=np.int16), format="s16", layout="mono")
    frame.sample_rate = rate
    for packet in (*stream.encode(frame), *stream.encode(None)):
        container.mux(packet)


def wav_bytes(seconds: float = 0.2) -> bytes:
    """A short silent mono WAV."""
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="wav") as container:
        _audio(container, "pcm_s16le", seconds)
    return buffer.getvalue()


def mp4_bytes(seconds: int = 1, sound: bool = False) -> bytes:
    """A short MP4 of one colour, with a silent sound track when ``sound`` is set."""
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp4") as container:
        video = container.add_stream("mpeg4", rate=4)
        video.width, video.height, video.pix_fmt = 64, 48, "yuv420p"
        audio = container.add_stream("aac", rate=16000) if sound else None
        if audio is not None:
            audio.layout = "mono"
        for _ in range(4 * seconds):
            picture = av.VideoFrame.from_ndarray(np.full((48, 64, 3), 90, dtype=np.uint8), format="rgb24")
            for packet in video.encode(picture):
                container.mux(packet)
        for packet in video.encode(None):
            container.mux(packet)
        if audio is not None:
            frame = av.AudioFrame.from_ndarray(np.zeros((1, 16000 * seconds), dtype=np.float32), format="fltp", layout="mono")
            frame.sample_rate = 16000
            for packet in (*audio.encode(frame), *audio.encode(None)):
                container.mux(packet)
    return buffer.getvalue()
