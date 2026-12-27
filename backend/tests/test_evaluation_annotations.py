import json
from pathlib import Path

from scripts import validate_evaluation_annotations as annotations


def _common(video_id="v1", schema="shot-annotation-1.0"):
    return {
        "schema_version": schema,
        "data_role": "thesis_evaluation_annotation",
        "video_id": video_id,
        "annotator_id": "annotator_01",
        "review_status": "double_checked",
    }


def test_three_layer_annotation_files_validate(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(annotations, "ROOT", tmp_path)
    (tmp_path / "annotations/shots").mkdir(parents=True)
    (tmp_path / "annotations/subtitles").mkdir(parents=True)
    (tmp_path / "annotations/retrieval").mkdir(parents=True)
    (tmp_path / "annotations/edit_requests").mkdir(parents=True)
    shot = dict(_common(), shot_id="s1", start_seconds=0.0, end_seconds=5.0,
                transition_type="hard_cut", representative_frame_seconds=2.5)
    subtitle = dict(_common(schema="subtitle-annotation-1.0"), subtitle_id="sub1", start_seconds=0.2, end_seconds=1.8, text="测试文本")
    retrieval = dict(_common(schema="retrieval-annotation-1.0"), query_id="q1", query="红色画面", expected_shot_ids=["s1"],
                     acceptable_shot_ids=[], forbidden_shot_ids=[])
    edit = dict(_common(schema="edit-request-annotation-1.0"), request_id="edit1", instruction="保留开头", expected_segments=[
        {"start_seconds": 0.0, "end_seconds": 4.0, "must_keep_text": "开头", "must_keep_shot_ids": ["s1"]}
    ])
    paths = {
        "shot_annotation_path": "annotations/shots/v1.jsonl",
        "subtitle_annotation_path": "annotations/subtitles/v1.jsonl",
        "retrieval_annotation_path": "annotations/retrieval/v1.jsonl",
        "edit_request_annotation_path": "annotations/edit_requests/v1.jsonl",
    }
    for field, record in (
        ("shot_annotation_path", shot),
        ("subtitle_annotation_path", subtitle),
        ("retrieval_annotation_path", retrieval),
        ("edit_request_annotation_path", edit),
    ):
        (tmp_path / paths[field]).write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"videos": [{"video_id": "v1", "duration_seconds": 10, **paths}]}), encoding="utf-8")

    assert annotations.validate_annotation_manifest(manifest) == []


def test_annotation_validation_rejects_overlap_and_unknown_shot(tmp_path: Path):
    path = tmp_path / "shots.jsonl"
    records = [
        dict(_common(), shot_id="s1", start_seconds=0.0, end_seconds=4.0, transition_type="hard_cut"),
        dict(_common(), shot_id="s2", start_seconds=3.0, end_seconds=5.0, transition_type="hard_cut"),
    ]
    path.write_text("\n".join(json.dumps(item) for item in records), encoding="utf-8")
    errors = annotations.validate_annotation_file(path, "shot", video_id="v1", duration=10)
    assert any("区间重叠" in error for error in errors)

    retrieval = tmp_path / "retrieval.jsonl"
    retrieval.write_text(json.dumps(dict(_common(schema="retrieval-annotation-1.0"), query_id="q1", query="测试",
                                         expected_shot_ids=["missing"], acceptable_shot_ids=[],
                                         forbidden_shot_ids=[])), encoding="utf-8")
    errors = annotations.validate_annotation_file(
        retrieval, "retrieval", video_id="v1", duration=10, shot_ids={"s1"},
    )
    assert any("不存在的镜头" in error for error in errors)
