"""Edit Script 的五类静态校验。"""

import math

from backend.app.domain.edit_script import ALLOWED_OPS, EditScript, ValidationIssue, ValidationResult


def validate_edit_script(script: EditScript, source_duration: float | None = None) -> ValidationResult:
    issues: list[ValidationIssue] = []
    clips = script.clips

    if script.version < 1:
        issues.append(ValidationIssue("完整性", "version", "脚本版本必须大于等于 1", "将 version 设置为 1 或更高"))
    if script.target_duration_seconds is not None and script.target_duration_seconds <= 0:
        issues.append(ValidationIssue("时长约束", "target_duration_seconds", "目标时长必须大于 0", "填写正数秒数"))

    if not clips:
        issues.append(ValidationIssue("完整性", "clips", "脚本至少需要一个操作", "添加 SELECT 和 TRIM 操作"))

    for index, operation in enumerate(clips):
        path = f"clips[{index}]"
        op = operation.get("op")
        if op not in ALLOWED_OPS:
            issues.append(ValidationIssue("完整性", f"{path}.op", f"未知操作 {op!r}", "使用允许的操作原语"))

        if op == "TRIM":
            start = operation.get("start_seconds")
            end = operation.get("end_seconds")
            pre_roll = operation.get("pre_roll", 0)
            post_roll = operation.get("post_roll", 0)
            for field_name, value in (("pre_roll", pre_roll), ("post_roll", post_roll)):
                if value is not None and (not isinstance(value, (int, float)) or value < 0):
                    issues.append(ValidationIssue("时间单调性", f"{path}.{field_name}", "留白时间不能为负数", "填写非负秒数"))
            if start is not None and start < 0:
                issues.append(ValidationIssue("越界", f"{path}.start_seconds", "裁剪开始时间不能小于 0", "调整裁剪开始时间"))
            if start is not None and end is not None and start > end:
                issues.append(ValidationIssue("时间单调性", path, "起始时间晚于结束时间", "调整起止时间顺序"))
            if start is not None and end is not None and start == end:
                issues.append(ValidationIssue("时间单调性", path, "裁剪区间不能为零时长", "扩大裁剪范围"))
            if source_duration is not None and end is not None and end > source_duration:
                issues.append(ValidationIssue("越界", path, "裁剪结束时间超过素材时长", "缩短裁剪范围"))

        if op == "SUBTITLE" and not operation.get("source"):
            issues.append(ValidationIssue("完整性", f"{path}.source", "字幕操作缺少 source", "填写 asr 或字幕文件路径"))

        if op == "EXPORT":
            export_format = operation.get("format", "mp4")
            if export_format not in {"mp4", "mov", "mkv"}:
                issues.append(ValidationIssue("完整性", f"{path}.format", "暂不支持该导出格式", "使用 mp4、mov 或 mkv"))

    export_positions = [i for i, item in enumerate(clips) if item.get("op") == "EXPORT"]
    if clips and clips[-1].get("op") != "EXPORT":
        issues.append(ValidationIssue("依赖顺序", "clips", "EXPORT 必须是末操作", "将 EXPORT 移到脚本末尾"))
    if len(export_positions) > 1:
        issues.append(ValidationIssue("完整性", "clips", "脚本只能包含一个 EXPORT", "删除多余的 EXPORT"))

    select_positions = [i for i, item in enumerate(clips) if item.get("op") == "SELECT"]
    trim_positions = [i for i, item in enumerate(clips) if item.get("op") == "TRIM"]
    if trim_positions and (not select_positions or min(trim_positions) < min(select_positions)):
        issues.append(ValidationIssue("依赖顺序", "clips", "SELECT 必须先于 TRIM", "先选择素材，再执行裁剪"))

    # 每个 SELECT 后面必须出现至少一个 TRIM，避免未经确认的整段素材直接进入成片。
    for select_index in select_positions:
        next_select = next((i for i in select_positions if i > select_index), len(clips))
        if not any(item.get("op") == "TRIM" for item in clips[select_index + 1 : next_select]):
            issues.append(ValidationIssue("完整性", f"clips[{select_index}]", "每个 SELECT 后必须有 TRIM", "为选中的镜头添加裁剪范围"))

    removed = 0.0
    pauses = [i for i, item in enumerate(clips) if item.get("op") == "DELETE_SILENCE"]
    if pauses:
        i = pauses[0]
        path = f"clips[{i}]"
        if (len(pauses) > 1 or not trim_positions or max(trim_positions) >= i or
                any(item.get("op") in ("SUBTITLE", "EXPORT") for item in clips[:i])):
            issues.append(ValidationIssue("依赖顺序", path, "缩短停顿只能在全部裁剪后、字幕和导出前执行一次"))
        cuts = clips[i].get("cuts", [])
        if not isinstance(cuts, list):
            issues.append(ValidationIssue("完整性", path, "停顿剪点应为列表"))
            cuts = []
        last = {}
        for index, cut in enumerate(cuts):
            try:
                n, a, b = cut["segment"], cut["start"], cut["end"]
                if type(n) is not int or not 1 <= n <= len(trim_positions):
                    raise ValueError()
                trim = clips[trim_positions[n-1]]
                if (not math.isfinite(a) or not math.isfinite(b) or
                        not last.get(n, trim["start_seconds"]) < a < b < trim["end_seconds"]):
                    raise ValueError()
                last[n] = b
                removed += b-a
            except (KeyError, TypeError, ValueError, OverflowError):
                issues.append(ValidationIssue("越界", f"{path}.cuts[{index}]", "停顿须在片段内部、递增且无重叠"))

    unresolved = pauses and "cuts" not in clips[pauses[0]]
    if script.target_duration_seconds is not None and source_duration is not None and not unresolved:
        explicit_ranges = [
            (float(item["start_seconds"]), float(item["end_seconds"]))
            for item in clips
            if item.get("op") == "TRIM" and item.get("start_seconds") is not None and item.get("end_seconds") is not None
        ]
        if explicit_ranges:
            total = sum(end - start for start, end in explicit_ranges) - removed
            for item in clips:
                if item.get("op") == "CONCAT" and item.get("transition") == "crossfade":
                    fade = item.get("duration", 0)
                    if not isinstance(fade, (int, float)) or fade <= 0:
                        issues.append(ValidationIssue("时长约束", "clips", "交叉淡化需要正数时长"))
                    else:
                        total -= fade * (len(explicit_ranges) - 1)
            if abs(total - script.target_duration_seconds) > 0.5:
                issues.append(
                    ValidationIssue(
                        "时长约束",
                        "target_duration_seconds",
                        f"显式裁剪总时长 {total:.3f}s 与目标 {script.target_duration_seconds:.3f}s 偏差超过 0.5s",
                        "调整裁剪区间或目标时长",
                    )
                )

    return ValidationResult(valid=not issues, issues=issues)

