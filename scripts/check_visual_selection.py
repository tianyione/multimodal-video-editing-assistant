"""对同一批真实代表帧检查工作台实际选段，分开统计拒绝、错选和缺失内容误放。"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "4")

from fastapi.testclient import TestClient
from backend.app import config, main, studio
from backend.app.domain.models import TaskStatus
from backend.app.services.content_selection import confident
from backend.app.services.studio_plan import SCENES
from backend.app.storage.project_store import ProjectStore
from scripts.evaluate_retrieval_corpus import key, load_project, search_project


def classify(selected, expected):
    if not expected:
        return "false_accept" if selected else "correct_reject"
    if not selected:
        return "rejected"
    return "hit" if set(selected) <= set(expected) else "wrong"


def run(output, unassisted=False):
    corpus = ROOT / "data/real_samples/retrieval_corpus"
    labels = json.loads((corpus / "frame_queries.json").read_text(encoding="utf8"))
    checks = json.loads((corpus / "selection_checks.json").read_text(encoding="utf8"))
    provider = studio.build_clip_provider()
    sets = [("original", labels), ("additional", checks)]
    if unassisted:
        from backend.app.services.visual_describer import RuleBasedVisualDescriber
        describer = RuleBasedVisualDescriber()
        labels["descriptions"] = {}
        manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf8"))
        for item in manifest["samples"]:
            folder = Path(item["shots_path"]).parent
            for shot in json.loads((folder / "shots.json").read_text(encoding="utf8")):
                frame = folder / "frames" / (shot["shot_id"] + ".jpg")
                labels["descriptions"][item["id"] + "/" + shot["shot_id"]] = describer.describe([frame])[0].text
        labels["annotation_status"] = describer.provider
        sets = [("unassisted", {"queries": checks["unassisted"]})]
    report = {"role": "engineering_development_sample", "descriptions": labels["annotation_status"],
              "queries": checks["annotation_status"], "rows": []}
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        project = load_project(corpus / "manifest.json", Path(folder) / "index", provider, labels["descriptions"])
        project.project_id = "abcd12345678"
        for video in project.videos:
            video.status = TaskStatus.SUCCESS
            video.duration_seconds = max(s.end_seconds for s in video.shots)
        ProjectStore(Path(folder) / "projects").save(project)
        with patch.object(config, "settings", config.Settings(data_root=folder)), \
                patch.object(studio, "build_clip_provider", return_value=provider), TestClient(main.create_app()) as client:
            for group, sample in sets:
                for case in sample["queries"]:
                    q, expected = case["query"], case["relevant"]
                    ranked = search_project(project, q, 100, embedding_provider=provider)["results"]
                    if not ranked or ranked[0]["strategy"] != "clip_fused_lexical_rerank":
                        raise RuntimeError("缺少真实 CLIP 检索结果")
                    first = next((key(r) for r in ranked if confident(r, q, SCENES)), None)
                    response = client.post(f"/projects/{project.project_id}/plan", json={"instruction": q})
                    body = response.json()
                    if response.status_code not in (200, 422):
                        response.raise_for_status()
                    selected = [key(s) for s in body["metadata"]["plan"]["segments"]] if response.is_success else []
                    report["rows"].append(dict(query=q, group=group, expected=expected, selected=selected,
                                               image_scores=[x["image_score"] for x in ranked[:3]],
                                               detail=body.get("detail"), plan=classify(selected, expected),
                                               gate=classify([first] if first else [], expected)))
    report["provider"] = provider.metadata
    report["summary"] = {group: {kind: dict(Counter(r[kind] for r in report["rows"] if r["group"] == group))
                                  for kind in ("gate", "plan")} for group, _ in sets}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(report["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--unassisted", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    os.environ.update(VIDEO_ASSISTANT_ENABLE_CLIP="1", VIDEO_ASSISTANT_CLIP_OFFLINE="1",
                      VIDEO_ASSISTANT_CLIP_DEVICE="cpu",
                      VIDEO_ASSISTANT_CLIP_CHECKPOINT=str(ROOT / "models/clip/ViT-B-32.pt"))
    run(args.output, args.unassisted)
