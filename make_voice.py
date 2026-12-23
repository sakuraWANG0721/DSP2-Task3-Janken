import subprocess
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

voices = {
    "start": "じゃんけん、ぽん！",
    "draw": "あいこでしょ！",
    "win": "あなたの勝ち！",
    "lose": "あなたの負け！"
}
folder = Path(__file__).parent / "sounds"
folder.mkdir(exist_ok=True)

# Macの日本語音声を使い、最後の無音を短くする
with TemporaryDirectory() as tmp:
    for name, words in voices.items():
        path = Path(tmp) / "speech.wav"
        subprocess.run(["say", "-v", "Kyoko", "-r", "185", "-o", str(path),
                        "--file-format=WAVE", "--data-format=LEI16@22050", words], check=True)
        with wave.open(str(path), "rb") as src:
            data = src.readframes(src.getnframes())
            samples = memoryview(data).cast("h")
            end = len(samples)
            while end > 0 and abs(samples[end - 1]) < 120:
                end -= 1
            if not end:
                raise ValueError("音声がありません")
            with wave.open(str(folder / (name + ".wav")), "wb") as out:
                out.setparams(src.getparams())
                out.writeframes(data[:2 * (end + 1100)])
