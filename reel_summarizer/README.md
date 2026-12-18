# 릴스 요약기

인스타그램 릴스 링크를 넣으면 **캡션 + 음성 받아쓰기 + 장면 캡처**를 모아 Claude가 한국어로 요약합니다.

## 설치
```bash
pip install -r requirements.txt   # ffmpeg 도 필요 (brew install ffmpeg / apt install ffmpeg)
ant auth login                    # 또는 ANTHROPIC_API_KEY 환경변수 설정
```

## 사용
```bash
python summarize_reel.py "https://www.instagram.com/reel/XXXX/"
python summarize_reel.py URL --cookies-from-browser chrome   # 로그인 요구 시
python summarize_reel.py --file video.mp4 --caption "캡션"    # 로컬 파일
python summarize_reel.py URL --save summary.md               # 요약 저장
python summarize_reel.py URL --extract-only out/             # API 없이 재료만 추출
```

옵션: `--whisper-model` (tiny~large-v3, 기본 small), `--frames` (기본 6), `--effort` (기본 medium).

## 한계
- 비공개 계정, 연령 제한 게시물은 쿠키가 있어야 받아집니다.
- 받아쓰기는 자동 인식이라 고유명사·전문용어가 틀릴 수 있습니다.
- 장면은 일정 간격으로만 캡처하므로 짧게 지나가는 화면 자막은 빠질 수 있습니다.
