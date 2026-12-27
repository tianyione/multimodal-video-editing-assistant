from threading import Event
import time

from fastapi.testclient import TestClient

from backend.app import main, config
from backend.app.domain.models import Project, Video
from backend.app.services import demand_analysis
from backend.app.services.speech_blocks import global_words, windows
from backend.app.storage.project_store import ProjectStore


def test_overlapping_context_owns_only_once():
    assert list(windows(155)) == [(0,30,0,32), (30,150,28,152), (150,155,148,155)]
    words = [dict(text="模式",start=29.8,end=30.2)]
    assert not list(global_words(words,0,0,30))
    assert list(global_words([dict(text="模式",start=1.8,end=2.2)],28,30,60)) == [
        dict(word="模式",start=30,end=30.2)]


def test_block_sizes_have_distinct_window_layouts():
    sixty = list(windows(305, size=60))
    one_twenty = list(windows(305, size=120))
    one_eighty = list(windows(305, size=180))
    assert [row[1] for row in sixty] != [row[1] for row in one_twenty]
    assert [row[1] for row in one_twenty] != [row[1] for row in one_eighty]


def test_incremental_pause_resume_and_edit(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "settings", config.Settings(data_root=str(tmp_path)))
    monkeypatch.setenv("VIDEO_ASSISTANT_RUN_ISOLATED_ASR","1")
    store = ProjectStore(tmp_path/"projects")
    video = Video("src","in.mp4",90,metadata={"upload_status":"validated","has_audio":True})
    store.save(Project("p","t",[video]))
    first = Event()

    def fake(source,duration,folder,model,lang,publish,stop):
        publish(0,30,[dict(text="测试关键词",start=4,end=7,words=[])])
        if not first.is_set():
            first.set()
            assert stop.wait(6)
        else:
            publish(30,90,[dict(text="新的内容",start=32,end=38,words=[])])

    monkeypatch.setattr(demand_analysis,"stream",fake)
    with TestClient(main.create_app()) as c:
        b="/projects/p/videos/src"
        job=c.post(b+"/process/async?mode=speech").json()["task_id"]
        assert first.wait(5)
        assert c.post("/projects/p/plan",json={"instruction":"关键词的对白"}).status_code==200
        assert c.post("/projects/p/plan",json={"instruction":"关键词的所有对白"}).status_code==422
        assert c.put(b+"/subtitles/block_0_0",json={"text":"用户校订"}).status_code==200
        assert c.post(b+"/pause").status_code==200
        for _ in range(100):
            r=c.get("/tasks/"+job).json()
            if r["status"]=="success":
                break
            time.sleep(.02)
        assert r["result"]["paused"]
        assert c.post(b+"/process?mode=speech").status_code==200
        v=store.load("p").videos[0]
        assert [s.text for s in v.subtitles]==["用户校订","新的内容"]
        assert v.metadata["speech_until"]==90
