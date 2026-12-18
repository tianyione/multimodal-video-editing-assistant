"""把本会话对示例关键帧的人工复核写入结果。

这不是云端模型调用结果。它用于在云端接口未配置时验证描述字段、检索输入
和项目状态落盘格式，后续接入正式视觉模型时可以用同一字段替换。
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEW = {
    "mixkit_interview_job_6052": "室内求职面试，男子手持文件，桌旁有郁金香",
    "mixkit_interview_office_5660": "办公室面试，女性记录，面对男性候选人",
    "mixkit_waterfall_forest_2213": "森林瀑布落在岩石上，周围是绿色植被",
    "mixkit_sunset_beach_2168": "海边橙色日落，海面与棕榈树形成剪影",
}


def main() -> int:
    result_root = ROOT / "data" / "real_samples" / "results"
    report = []
    for sample_id, description in REVIEW.items():
        shots_path = result_root / sample_id / "shots.json"
        shots = json.loads(shots_path.read_text(encoding="utf-8"))
        for shot in shots:
            shot["description"] = description
            shot.setdefault("metadata", {})["visual_provider"] = "assistant_review"
            shot["metadata"]["visual_confidence"] = 0.60
            shot["metadata"]["visual_review_note"] = "本地开发复核结果，未调用云端视觉 API"
        shots_path.write_text(json.dumps(shots, ensure_ascii=False, indent=2), encoding="utf-8")
        report.append({"id": sample_id, "description": description, "provider": "assistant_review"})
    report_path = result_root / "assistant_visual_review.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
