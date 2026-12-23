"""隔离推理进程。一次载入，逐块写回带词级时间戳的转写。"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.app.services.asr_pipeline import transcribe_to_srt


def main():
    from backend.app.services.speech_repair import recover
    from faster_whisper import WhisperModel
    model = WhisperModel(sys.argv[1], device="cpu", compute_type="int8", cpu_threads=4, num_workers=1)
    for line in sys.stdin:
        file, output, lang = json.loads(line)
        records, _ = transcribe_to_srt(file, language=lang, loaded_model=model)
        records = recover(file, records, model, lang)
        Path(output).write_text(json.dumps(records, ensure_ascii=False), encoding="utf8")
        print("block ready", flush=True)


if __name__ == "__main__":
    main()
