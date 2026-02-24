import sys
import re
import subprocess
from datetime import datetime
from pathlib import Path
import whisper
import shutil

# ==============================
# CONFIGURATION
# ==============================
# Set COOKIES_FILE to a path like "/app/cookies.txt" ONLY if you need
# to access age-restricted or private videos. Leave as None for public videos.
COOKIES_FILE = None

AUDIO_DIR = Path("extracted_audio")
TRANSCRIPT_DIR = Path("transcripts")
WHISPER_MODEL = "medium"  # tiny, base, small, medium, large

# ==============================
# UTILITY FUNCTIONS
# ==============================

def check_ffmpeg():
    if shutil.which("ffmpeg") is None:
        print("Error: ffmpeg not found.")
        print("  Ubuntu/Debian: sudo apt install ffmpeg")
        print("  Windows:       choco install ffmpeg  OR  winget install ffmpeg")
        sys.exit(1)

def sanitize_title(title: str) -> str:
    return "".join(x for x in title if x.isalnum() or x in " _-").rstrip()[:80]

def build_yt_dlp_base_args() -> list:
    """Build base yt-dlp args without cookies (works for public videos)."""
    args = ["yt-dlp"]
    if COOKIES_FILE:
        args += ["--cookies", COOKIES_FILE]
    return args

def run_yt_dlp_command(args: list, retries: int = 2):
    for attempt in range(retries + 1):
        try:
            result = subprocess.run(
                args,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
                text=True
            )
            return result.stdout.strip()
        except subprocess.CalledProcessError as e:
            if attempt == retries:
                print("yt-dlp failed:")
                print(e.stderr)
                raise
            print(f"Retrying yt-dlp... ({attempt + 1}/{retries})")

# ==============================
# DOWNLOAD AUDIO
# ==============================

def download_audio(video_url: str) -> Path:
    AUDIO_DIR.mkdir(exist_ok=True)

    base = build_yt_dlp_base_args()

    args_title = base + ["--get-title", video_url]
    args_download = base + [
        "--no-part",
        "-x", "--audio-format", "mp3",
        "-o", str(AUDIO_DIR / "%(title)s.%(ext)s"),
        video_url
    ]

    # Get video title
    print("Fetching video title...")
    video_title = run_yt_dlp_command(args_title)
    sanitized_title = sanitize_title(video_title)
    output_file = AUDIO_DIR / f"{sanitized_title}.mp3"

    # Skip if already downloaded
    if output_file.exists():
        print(f"Audio already exists: {output_file.name}")
        return output_file

    # Download audio
    print("Downloading audio...")
    run_yt_dlp_command(args_download)

    # yt-dlp may sanitize the filename differently — find the actual file
    if not output_file.exists():
        matches = list(AUDIO_DIR.glob("*.mp3"))
        if not matches:
            raise FileNotFoundError("Audio file was not created. Check yt-dlp output above.")
        # Pick the most recently modified mp3
        output_file = max(matches, key=lambda f: f.stat().st_mtime)
        print(f"Note: file saved as '{output_file.name}' (title sanitization differed)")

    print(f"Downloaded: {output_file.name}")
    return output_file

# ==============================
# TEXT CLEANING
# ==============================

def remove_timestamps(text: str) -> str:
    return re.sub(r'\[.*?\]', '', text)

def remove_special_characters(text: str) -> str:
    return re.sub(r'[^A-Za-z0-9\s\.\,\?\!]', '', text)

def remove_duplicate_lines(text: str) -> str:
    lines = text.split('\n')
    seen = set()
    result = []
    for line in lines:
        if line.strip() and line not in seen:
            seen.add(line)
            result.append(line)
    return '\n'.join(result)

def clean_text(text: str) -> str:
    text = remove_timestamps(text)
    text = remove_special_characters(text)
    text = remove_duplicate_lines(text)
    return text.strip()

# ==============================
# TRANSCRIPTION
# ==============================

def transcribe_audio(audio_path: Path, model) -> Path:
    TRANSCRIPT_DIR.mkdir(exist_ok=True)
    output_path = TRANSCRIPT_DIR / f"{audio_path.stem}.txt"

    print("Transcribing audio (this may take a while)...")
    result = model.transcribe(str(audio_path))

    with open(output_path, "w", encoding="utf-8") as f:
        for segment in result["segments"]:
            start_time = datetime.utcfromtimestamp(segment["start"]).strftime("%H:%M:%S")
            cleaned = clean_text(segment["text"])
            if cleaned:
                f.write(f"{start_time}: {cleaned}\n")

    print(f"Transcript saved: {output_path.name}")
    return output_path

# ==============================
# MAIN
# ==============================

def main():
    check_ffmpeg()

    # Accept URL from command line, or fall back to hardcoded default
    if len(sys.argv) > 1:
        video_url = sys.argv[1]
    else:
        video_url = "https://www.youtube.com/watch?v=jJ9jPzPdyDg"

    print(f"Processing: {video_url}")

    try:
        audio_path = download_audio(video_url)

        print(f"Loading Whisper model ({WHISPER_MODEL})...")
        model = whisper.load_model(WHISPER_MODEL)

        transcript_path = transcribe_audio(audio_path, model)

        print("\n✅ Completed successfully")
        print(f"Transcript location: {transcript_path}")

    except Exception as e:
        print("\n❌ Error occurred:")
        print(e)
        sys.exit(1)

if __name__ == "__main__":
    main()