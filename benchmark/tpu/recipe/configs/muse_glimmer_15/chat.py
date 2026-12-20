"""Send local media inline to a Glimmer chat server. Omit files for a color check."""

import argparse
import base64
import io
from pathlib import Path

import av
import requests
from PIL import Image


def media(kind, mime, data):
    url = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
    key = f"{kind}_url"
    return {"type": key, key: {"url": url}}


def example_media():
    still = io.BytesIO()
    Image.new("RGB", (448, 448), "red").save(still, format="PNG")
    clip = io.BytesIO()
    with av.open(clip, "w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=2)
        stream.codec_context.width = stream.codec_context.height = 224
        for _ in range(8):
            frame = av.VideoFrame.from_image(Image.new("RGB", (224, 224), "blue"))
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return [
        media("video", "video/mp4", clip.getvalue()),
        media("image", "image/png", still.getvalue()),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--video", type=Path, help="short MP4 clip")
    parser.add_argument("--image", type=Path, help="PNG or JPEG image")
    parser.add_argument("--prompt")
    args = parser.parse_args()

    content = []
    if args.video:
        content.append(media("video", "video/mp4", args.video.read_bytes()))
    if args.image:
        with Image.open(args.image) as image:
            mime = image.get_format_mimetype()
        if mime not in ("image/jpeg", "image/png"):
            parser.error("Use a PNG or JPEG image")
        content.append(media("image", mime, args.image.read_bytes()))
    if content:
        prompt = "Describe the supplied media in one sentence."
    else:
        content = example_media()
        prompt = "Name the color of the video and then the color of the still image. Answer in that order."
    content.append({"type": "text", "text": args.prompt or prompt})

    response = requests.post(
        f"{args.url.rstrip('/')}/v1/chat/completions",
        json={
            "model": "muse-glimmer-1.5",
            "messages": [{"role": "user", "content": content}],
            "reasoning_effort": "low",
            "temperature": 0,
            "max_tokens": 512,
        },
        timeout=300,
    )
    response.raise_for_status()
    choice = response.json()["choices"][0]
    answer = choice["message"].get("content")
    if not answer:
        raise SystemExit(
            f"No final answer. Finish reason was {choice['finish_reason']}."
        )
    print(answer)


if __name__ == "__main__":
    main()
