import time

from fastapi.testclient import TestClient

from backend.app import config, main
from backend.app.domain.models import Project, Video
from backend.app.services import demand_analysis
from backend.app.services.speech_blocks import windows
from backend.app.services.speech_ranges import append_block, coverage, missing
from backend.app.storage.project_store import ProjectStore


def test_absolute_windows_and_sparse_bounds():
    assert list(windows(7200, interval=(7150,7199))) == [
        (7150,7180,7148,7182), (7180,7199,7178,7200)]
    assert list(missing([[0,30],[60,80]],20,85)) == [(30,60),(80,85)]
    assert not list(missing([[0,30],[60,80]],61,74))


def test_fill_around_preedited_and_deleted_subtitles():
    video = Video("a","a.mp4",100)
    append_block(video,40,60,[dict(start=45,end=47,text="原句")])
    video.subtitles[0].text = "校订"
    append_block(video,0,100,[dict(start=1,end=5,text="开始"),
                               dict(start=44,end=49,text="不可替换"),
                               dict(start=55,end=57,text="不可还原"),
                               dict(start=70,end=75,text="结尾")])
    assert coverage(video)==[[0,100]]
    assert [s.text for s in video.subtitles] == ["开始","校订","结尾"]
    assert video.metadata["asr_status"]=="success_isolated_environment"


def test_prepare_only_requests_explicit_subtitled_interval(tmp_path, monkeypatch):
    monkeypatch.setattr(config,"settings",config.Settings(data_root=str(tmp_path)))
    monkeypatch.setenv("VIDEO_ASSISTANT_RUN_ISOLATED_ASR","1")
    store = ProjectStore(tmp_path/"projects")
    source = Video("v","long.mkv",8000,metadata={"has_audio":True,"upload_status":"validated"})
    store.save(Project("p","test",[source]))
    calls = []

    def fake(*args, interval):
        calls.append(interval)
        args[5](*interval,[dict(start=7200,end=7210,text="访谈",words=[])])

    monkeypatch.setattr(demand_analysis,"stream",fake)
    with TestClient(main.create_app()) as c:
        url="/projects/p/plan"
        process="/projects/p/videos/v/process/async?mode="
        for args in ("speech&start_seconds=1","speech&start_seconds=-1&end_seconds=4",
                     "visual&start_seconds=2&end_seconds=4","speech&start_seconds=3&end_seconds=9000"):
            assert c.post(process+args).status_code==422
        for text in ("截取02:00:00到02:00:10","截取0到10秒，不加字幕","所有视频加字幕"):
            assert c.post(url+"/prepare",json={"instruction":text}).json()=={}
        body={"instruction":"截取02:00:00到02:00:10，加中文字幕"}
        job=c.post(url+"/prepare",json=body).json()["task_id"]
        for _ in range(100):
            result=c.get("/tasks/"+job).json()
            if result["status"]=="success":
                break
            time.sleep(.02)
        assert result["result"]["speech_until"]==0
        assert c.post(url+"/prepare",json=body).json()=={}
        assert calls==[(7200,7210)]
        from backend.app.services.content_selection import dialogue_ranges
        hit = dialogue_ranges(store.load("p").videos[0],"访谈")[0]
        assert (hit["start"],hit["end"]) == (7200,7210)
        assert c.post(url,json=body).json()["metadata"]["captions"]==[dict(start=0,end=10,text="访谈")]
        assert c.post(url,json={"instruction":"截取7199到7205秒，带字幕"}).status_code==422


def test_do_not_join_words_across_unprocessed_gap():
    from backend.app.services.content_selection import dialogue_ranges
    video = Video("a","a.mp4",100)
    append_block(video,0,10,[dict(start=8,end=10,text="互联网")])
    append_block(video,10.1,15,[dict(start=10.1,end=13,text="医院")])
    assert dialogue_ranges(video,"互联网医院")==[]
    assert dialogue_ranges(video,"医院")[0]["start"] >= 10.1


def test_resume_after_worker_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(config,"settings",config.Settings(data_root=str(tmp_path)))
    monkeypatch.setenv("VIDEO_ASSISTANT_RUN_ISOLATED_ASR","1")
    store = ProjectStore(tmp_path/"projects")
    source = Video("v","long.mkv",8000,metadata={"has_audio":True,"upload_status":"validated"})
    store.save(Project("p","test",[source]))
    calls = []

    def fake(*args, interval):
        calls.append(interval)
        args[5](100,130,[dict(start=112,end=116,text="已保存",words=[])])
        if len(calls)==1:
            raise RuntimeError("worker stopped")
        args[5](130,150,[dict(start=135,end=140,text="续跑",words=[])])

    monkeypatch.setattr(demand_analysis,"stream",fake)
    for state in ["failed","success"]:
        with TestClient(main.create_app()) as client:
            job = client.post("/projects/p/videos/v/process/async?mode=speech&start_seconds=100&end_seconds=150").json()
            for _ in range(100):
                task = client.get("/tasks/"+job["task_id"]).json()
                if task["status"] in ("success","failed"):
                    break
                time.sleep(.02)
            assert task["status"] == state
    video = store.load("p").videos[0]
    assert [s.text for s in video.subtitles]==["已保存","续跑"]
    assert coverage(video)==[[100,150]]


def test_soft_clip_boundary_keeps_the_match_and_avoids_dangling_tail():
    from backend.app.services.content_selection import _clause_end
    tokens = ["讨论","压力","因为","认识了","朋友","因为","我们","可能","就","只能","在这里"]
    units = [(text,i,i+1) for i,text in enumerate(tokens)]
    assert _clause_end(units,1,9)==5
    assert _clause_end(units,6,9)==9
    assert _clause_end(units,1,5)==5
    units[4]=("正是",4,5)
    assert _clause_end(units,1,9)==9
