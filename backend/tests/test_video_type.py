from backend.app.services.video_type import classify_video_type, retrieval_weights


def test_no_audio_is_classified_as_scenery():
    result = classify_video_type(has_audio=False)
    assert result["label"] == "scenery"
    assert result["method"] == "heuristic_no_audio"


def test_interview_keyword_is_classified_as_interview():
    result = classify_video_type(has_audio=True, descriptions=["办公室面试场景"])
    assert result["label"] == "interview"


def test_audio_without_keyword_falls_back_to_oral():
    result = classify_video_type(has_audio=True, descriptions=["室内人物画面"])
    assert result["label"] == "oral"


def test_retrieval_weights_follow_project_policy():
    assert retrieval_weights("oral") == {"text": 0.7, "image": 0.3}
    assert retrieval_weights("scenery") == {"text": 0.3, "image": 0.7}
