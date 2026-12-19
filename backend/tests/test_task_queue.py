import time

from backend.app.services.task_queue import LocalTaskQueue


def test_local_task_queue_records_success():
    queue = LocalTaskQueue(max_workers=1)
    task = queue.submit("unit_test", lambda: {"value": 42})
    for _ in range(50):
        current = queue.get(task.task_id)
        if current and current.status == "success":
            break
        time.sleep(0.01)
    current = queue.get(task.task_id)
    assert current is not None
    assert current.status == "success"
    assert current.progress == 100
    assert current.result == {"value": 42}


def test_local_task_queue_records_failure():
    queue = LocalTaskQueue(max_workers=1)

    def fail():
        raise ValueError("测试失败")

    task = queue.submit("unit_test", fail)
    for _ in range(50):
        current = queue.get(task.task_id)
        if current and current.status == "failed":
            break
        time.sleep(0.01)
    current = queue.get(task.task_id)
    assert current is not None
    assert current.status == "failed"
    assert "ValueError" in (current.error or "")

