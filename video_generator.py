"""
video_generator.py — Local video generator using moviepy + gTTS.
Replaces json2video.com. Produces MP4 files served from /static/videos/.
"""
import os
import uuid
import textwrap
from pathlib import Path
from gtts import gTTS
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from moviepy import ImageClip, AudioFileClip, concatenate_videoclips

VIDEOS_DIR = Path(__file__).parent / "static" / "videos"
VIDEOS_DIR.mkdir(parents=True, exist_ok=True)


def _wrap_text(text: str, max_chars: int = 55) -> str:
    return "\n".join(textwrap.wrap(text, width=max_chars))


def _make_frame(
    title: str,
    body: str,
    width: int = 1280,
    height: int = 720,
    bg_color=(10, 13, 20),
    title_color=(0, 229, 255),
    body_color=(255, 255, 255),
) -> np.ndarray:
    """Create a single PIL image frame with title and body text."""
    img = Image.new("RGB", (width, height), color=bg_color)
    draw = ImageDraw.Draw(img)

    # Try loading a system font; fall back to default if not available
    try:
        title_font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 48)
        body_font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 30)
    except Exception:
        title_font = ImageFont.load_default()
        body_font = ImageFont.load_default()

    # Gradient-like top strip
    for y in range(80):
        alpha = int(255 * (1 - y / 80))
        draw.line([(0, y), (width, y)], fill=(0, 50, 80))

    # Title bar background
    draw.rectangle([(0, 80), (width, 180)], fill=(15, 20, 35))
    draw.line([(0, 180), (width, 180)], fill=(0, 229, 255), width=3)

    # Title text
    wrapped_title = _wrap_text(title, max_chars=60)
    draw.text((60, 100), wrapped_title, font=title_font, fill=title_color)

    # Body text background
    draw.rectangle([(40, 200), (width - 40, height - 40)], fill=(20, 28, 45))

    # Body text
    wrapped_body = _wrap_text(body, max_chars=72)
    draw.text((60, 220), wrapped_body, font=body_font, fill=body_color, spacing=10)

    # Bottom strip
    draw.rectangle([(0, height - 50), (width, height)], fill=(0, 50, 80))
    draw.text((60, height - 36), "CCMS Training Platform", font=body_font, fill=(0, 180, 220))

    return np.array(img)


def generate_video(title: str, body: str, video_type: str = "learn") -> str:
    """
    Generate a local MP4 training video with the given title and body text.
    Returns the relative URL path (e.g. /static/videos/abc123.mp4).
    """
    video_id = uuid.uuid4().hex[:12]
    mp4_path = VIDEOS_DIR / f"{video_id}.mp4"
    audio_path = VIDEOS_DIR / f"{video_id}_audio.mp3"

    try:
        # 1. Generate TTS audio from body text
        tts = gTTS(text=body[:500], lang="en", slow=False)
        tts.save(str(audio_path))
        
        # 2. Calculate duration from audio length
        audio_clip = AudioFileClip(str(audio_path))
        duration = max(audio_clip.duration, 5)  # at least 5 seconds

        # 3. Build the frame image
        frame = _make_frame(title=title, body=body)
        
        # 4. Create video clip
        video_clip = ImageClip(frame, duration=duration).with_audio(audio_clip)
        video_clip.write_videofile(
            str(mp4_path),
            fps=1,      # static frame → 1fps is fine and fast
            codec="libx264",
            audio_codec="aac",
            logger=None,
        )
        audio_clip.close()
        video_clip.close()

        # Clean up the temporary audio
        try:
            audio_path.unlink()
        except Exception:
            pass

        return f"/static/videos/{video_id}.mp4"

    except Exception as e:
        # Cleanup on failure
        for p in [mp4_path, audio_path]:
            try:
                p.unlink()
            except Exception:
                pass
        raise RuntimeError(f"Local video generation failed: {e}")
