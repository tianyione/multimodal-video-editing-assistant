"""用原始 ASR 项目逐项测量生成与导出，原项目只读，成片保留在指定空目录。"""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "4")

from fastapi.testclient import TestClient
from backend.app import config, main
from backend.app.storage.project_store import ProjectStore


def measure(project_id, instruction, folder):
    project = ProjectStore().load(project_id)
    folder.mkdir(parents=True, exist_ok=False)
    project.edit_scripts.clear()
    project.planning_requests.clear()
    ProjectStore(folder / "projects").save(project)
    base = "/projects/" + project_id
    with patch.object(config, "settings", config.Settings(data_root=str(folder))), TestClient(main.create_app()) as client:
        times = []
        plans = []
        for _ in range(3):
            start = time.perf_counter()
            response = client.post(base + "/plan", json={"instruction": instruction})
            times.append(round(time.perf_counter() - start, 4))
            if not response.is_success:
                raise RuntimeError(response.json())
            plans.append(response.json()["metadata"]["plan"])
        if not plans[0] == plans[1] == plans[2]:
            raise ValueError("连续三次方案不一致")
        start = time.perf_counter()
        job = client.post(base + "/exports", json=plans[0])
        job.raise_for_status()
        while time.perf_counter() - start < 600:
            task = client.get("/tasks/" + job.json()["task_id"]).json()
            if task["status"] == "failed":
                raise RuntimeError(task)
            if task["status"] == "success":
                break
            time.sleep(.05)
        else:
            raise TimeoutError("渲染超过 600 秒")
        elapsed = round(time.perf_counter() - start, 4)
        meta = task["result"]["metadata"]
        report = dict(plan_seconds=times, export_seconds=elapsed, plan=plans[0], output=meta["output"],
                      captions=meta.get("captions"), role="engineering_development_sample")
        (folder / "timing.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
        print(times, elapsed, meta["output"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("project_id")
    parser.add_argument("instruction")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    os.environ.update(VIDEO_ASSISTANT_ENABLE_CLIP="1", VIDEO_ASSISTANT_CLIP_OFFLINE="1",
                      VIDEO_ASSISTANT_CLIP_DEVICE="cpu",
                      VIDEO_ASSISTANT_CLIP_CHECKPOINT=str(ROOT / "models/clip/ViT-B-32.pt"))
    measure(args.project_id, args.instruction, args.folder)
