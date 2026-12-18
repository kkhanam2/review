#!/usr/bin/env python3
"""인스타그램 릴스 링크 → 내용 요약.

흐름
  1) yt-dlp 로 릴스 영상 + 메타데이터(캡션, 작성자 등) 다운로드
  2) faster-whisper 로 음성을 받아쓰기 (로컬에서 실행, 무료)
  3) ffmpeg 로 장면 몇 장을 캡처 (말이 없는 릴스, 화면 자막 대응)
  4) 캡션 + 받아쓰기 + 장면 이미지를 Claude 에 보내 요약

사용 예
  python summarize_reel.py "https://www.instagram.com/reel/XXXXXXXX/"
  python summarize_reel.py URL --cookies-from-browser chrome   # 로그인이 필요한 경우
  python summarize_reel.py --file my_video.mp4                 # 이미 받은 영상 파일
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import anthropic

MODEL = "claude-opus-5-5"

SYSTEM_PROMPT = """너는 짧은 세로 영상(인스타그램 릴스)의 내용을 정리해 주는 도우미다.
입력으로 게시물 캡션, 음성 받아쓰기(자동 인식이라 오타가 있을 수 있음), 영상에서 일정 간격으로 캡처한 장면 이미지가 주어진다.

규칙
- 주어진 자료에 있는 내용만 쓴다. 추측이 필요하면 '추정'이라고 밝힌다.
- 광고·협찬·제품 홍보로 보이면 그 사실을 적는다.
- 사실 주장이 들어 있으면 검증이 필요한 주장을 따로 표시한다. 진위 판단은 하지 않는다.
- 한국어로, 아래 형식을 지켜 답한다.

## 한 줄 요약
## 핵심 내용 (3~7개 bullet)
## 영상 구성 (시간 흐름대로 짧게)
## 검증이 필요한 주장 (없으면 '없음')
## 기타 (광고 여부, 언급된 제품·장소·링크 등)"""


@dataclass
class ReelData:
    video_path: Path
    caption: str = ""
    uploader: str = ""
    duration: float | None = None
    url: str = ""
    transcript: str = ""
    language: str = ""
    frames: list[Path] = field(default_factory=list)


# ---------------------------------------------------------------- 1. 다운로드
def download_reel(url: str, workdir: Path, cookies: str | None,
                  cookies_from_browser: str | None) -> ReelData:
    try:
        import yt_dlp
    except ImportError:
        sys.exit("yt-dlp 가 필요합니다:  pip install yt-dlp")

    opts = {
        "outtmpl": str(workdir / "reel.%(ext)s"),
        "format": "mp4/best",
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    if cookies:
        opts["cookiefile"] = cookies
    if cookies_from_browser:
        opts["cookiesfrombrowser"] = (cookies_from_browser,)

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            video_path = Path(ydl.prepare_filename(info))
    except yt_dlp.utils.DownloadError as e:
        sys.exit(
            f"다운로드 실패: {e}\n"
            "→ 비공개 계정이거나 인스타그램이 로그인을 요구하는 경우가 많습니다.\n"
            "  --cookies-from-browser chrome  또는  --cookies cookies.txt 옵션을 써 보세요."
        )

    return ReelData(
        video_path=video_path,
        caption=info.get("description") or info.get("title") or "",
        uploader=info.get("uploader") or info.get("channel") or "",
        duration=info.get("duration"),
        url=url,
    )


# ---------------------------------------------------------------- 2. 받아쓰기
def transcribe(video_path: Path, model_size: str) -> tuple[str, str]:
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("[!] faster-whisper 가 없어 음성 받아쓰기를 건너뜁니다 (pip install faster-whisper)",
              file=sys.stderr)
        return "", ""

    # 네트워크가 제한된 환경에서도 받아지도록 일반 CDN 경로 사용
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    try:
        model = WhisperModel(model_size, device="auto", compute_type="int8")
        segments, info = model.transcribe(str(video_path), vad_filter=True)
        lines = [f"[{s.start:5.1f}s] {s.text.strip()}" for s in segments if s.text.strip()]
    except Exception as e:  # 모델 다운로드 실패, 오디오 트랙 없음 등
        print(f"[!] 음성 받아쓰기 실패, 건너뜁니다: {type(e).__name__}: {e}", file=sys.stderr)
        return "", ""
    return "\n".join(lines), info.language


# ---------------------------------------------------------------- 3. 장면 캡처
def probe_duration(video_path: Path) -> float | None:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "json", str(video_path)],
            capture_output=True, text=True, check=True,
        ).stdout
        return float(json.loads(out)["format"]["duration"])
    except (subprocess.CalledProcessError, KeyError, ValueError, FileNotFoundError):
        return None


def extract_frames(video_path: Path, workdir: Path, n: int,
                   duration: float | None) -> list[Path]:
    if n <= 0:
        return []
    if not shutil.which("ffmpeg"):
        print("[!] ffmpeg 가 없어 장면 캡처를 건너뜁니다", file=sys.stderr)
        return []
    duration = duration or probe_duration(video_path)
    if not duration:
        return []

    frames = []
    for i in range(n):
        t = duration * (i + 0.5) / n  # 구간 가운데 지점
        out = workdir / f"frame_{i:02d}.jpg"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", str(video_path),
             "-frames:v", "1", "-vf", "scale=-2:768", "-q:v", "4", str(out)],
            check=False,
        )
        if out.exists() and out.stat().st_size > 0:
            frames.append(out)
    return frames


# ---------------------------------------------------------------- 4. Claude 요약
def build_content(reel: ReelData) -> list[dict]:
    content: list[dict] = []
    n = len(reel.frames)
    for i, frame in enumerate(reel.frames):
        t = (reel.duration or 0) * (i + 0.5) / max(n, 1)
        content.append({"type": "text", "text": f"[장면 {i + 1}/{n}, 약 {t:.0f}초]"})
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": base64.standard_b64encode(frame.read_bytes()).decode(),
            },
        })

    meta = [
        f"URL: {reel.url or '(로컬 파일)'}",
        f"작성자: {reel.uploader or '(알 수 없음)'}",
        f"길이: {reel.duration:.0f}초" if reel.duration else "길이: (알 수 없음)",
        f"음성 언어(자동 감지): {reel.language or '(없음)'}",
        "",
        "### 게시물 캡션",
        reel.caption or "(캡션 없음)",
        "",
        "### 음성 받아쓰기",
        reel.transcript or "(음성 없음 또는 인식 실패)",
        "",
        "위 자료로 이 릴스를 요약해 줘.",
    ]
    content.append({"type": "text", "text": "\n".join(meta)})
    return content


def summarize(reel: ReelData, effort: str) -> str:
    client = anthropic.Anthropic()
    try:
        with client.beta.messages.stream(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            thinking={"type": "adaptive"},
            output_config={"effort": effort},
            # 안전 분류기가 거절하면 서버가 다른 모델로 자동 재시도
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": build_content(reel)}],
        ) as stream:
            message = stream.get_final_message()
    except anthropic.AuthenticationError:
        sys.exit("API 인증 실패: `ant auth login` 을 하거나 ANTHROPIC_API_KEY 를 설정하세요.")
    except anthropic.RateLimitError:
        sys.exit("요청 한도 초과: 잠시 후 다시 시도하세요.")
    except anthropic.APIStatusError as e:
        sys.exit(f"API 오류 ({e.status_code}): {e.message}")
    except anthropic.APIConnectionError:
        sys.exit("API 서버에 연결하지 못했습니다. 네트워크를 확인하세요.")

    if message.stop_reason == "refusal":
        sys.exit("모델이 이 영상의 요약을 거절했습니다.")
    text = "".join(b.text for b in message.content if b.type == "text")
    if message.stop_reason == "max_tokens":
        text += "\n\n(출력 길이 한도에 걸려 잘렸습니다)"
    return text


def save_material(reel: ReelData, outdir: Path) -> None:
    """요약에 쓸 재료(메타데이터, 받아쓰기, 장면 이미지)를 폴더에 저장."""
    outdir.mkdir(parents=True, exist_ok=True)
    frames = []
    for f in reel.frames:
        dst = outdir / f.name
        shutil.copy(f, dst)
        frames.append(str(dst))
    material = {
        "url": reel.url, "uploader": reel.uploader, "duration": reel.duration,
        "language": reel.language, "caption": reel.caption,
        "transcript": reel.transcript, "frames": frames,
    }
    (outdir / "material.json").write_text(
        json.dumps(material, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(material, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description="인스타그램 릴스 요약기")
    p.add_argument("url", nargs="?", help="릴스 링크")
    p.add_argument("--file", help="URL 대신 로컬 영상 파일 사용")
    p.add_argument("--caption", default="", help="--file 사용 시 함께 넣을 캡션")
    p.add_argument("--cookies", help="Netscape 형식 cookies.txt 경로")
    p.add_argument("--cookies-from-browser", help="쿠키를 가져올 브라우저 (chrome, firefox, safari 등)")
    p.add_argument("--whisper-model", default="small",
                   help="tiny/base/small/medium/large-v3 (클수록 정확하고 느림, 기본 small)")
    p.add_argument("--frames", type=int, default=6, help="캡처할 장면 수 (0이면 이미지 없이)")
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--save", help="요약을 저장할 .md 경로")
    p.add_argument("--keep", action="store_true", help="다운로드한 영상·이미지를 지우지 않음")
    p.add_argument("--extract-only", metavar="DIR",
                   help="Claude 호출 없이 캡션·받아쓰기·장면 이미지를 DIR 에 저장만 함")
    args = p.parse_args()

    if not args.url and not args.file:
        p.error("릴스 URL 또는 --file 중 하나는 필요합니다")

    workdir = Path(tempfile.mkdtemp(prefix="reel_"))
    try:
        if args.file:
            src = Path(args.file).expanduser().resolve()
            if not src.exists():
                sys.exit(f"파일이 없습니다: {src}")
            reel = ReelData(video_path=src, caption=args.caption)
        else:
            print("1/4 릴스 다운로드 중...", file=sys.stderr)
            reel = download_reel(args.url, workdir, args.cookies, args.cookies_from_browser)

        reel.duration = reel.duration or probe_duration(reel.video_path)

        print("2/4 음성 받아쓰기 중...", file=sys.stderr)
        reel.transcript, reel.language = transcribe(reel.video_path, args.whisper_model)

        print("3/4 장면 캡처 중...", file=sys.stderr)
        reel.frames = extract_frames(reel.video_path, workdir, args.frames, reel.duration)

        if args.extract_only:
            save_material(reel, Path(args.extract_only))
            return

        print("4/4 Claude 로 요약 중...", file=sys.stderr)
        summary = summarize(reel, args.effort)

        print(summary)
        if args.save:
            Path(args.save).write_text(summary, encoding="utf-8")
            print(f"\n저장됨: {args.save}", file=sys.stderr)
    finally:
        if args.keep:
            print(f"작업 폴더: {workdir}", file=sys.stderr)
        else:
            shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
