# 真实数据登记与三层人工标注模板

本目录用于登记论文评测素材和编写三层人工真值。模板只描述字段，不包含真实媒体。每条真实数据都要先确认来源许可、文件哈希和 `family_id`，再选择 split。

## 三层标注协议

每段视频的人工真值分成三层。

1. 镜头层记录人工镜头边界、转场类型和代表帧位置，使用 `shot_annotation.template.json`。
2. 语音层记录人工校订字幕、时间戳和说话人信息，使用 `subtitle_annotation.template.json`。无有效语音的视频也应保留空的正式标注文件并在登记记录中注明原因。
3. 内容需求层记录检索查询和自动剪辑需求。检索使用 `retrieval_query.template.json`，剪辑需求使用 `edit_request.template.json`，两者分别支撑检索和剪辑指标。

标注文件按 JSONL 保存，每行一个对象。模板中的 `schema_version`、`data_role`、`video_id`、`annotator_id` 和 `review_status` 必须保留。正式锁定前，`review_status` 应达到 `double_checked` 或 `adjudicated`。

## 文件

- `video_registration.template.json` 记录一段视频及其来源、媒体属性和四类标注路径。
- `shot_annotation.template.json` 记录一个人工镜头边界。
- `subtitle_annotation.template.json` 记录一条人工字幕真值。
- `retrieval_query.template.json` 记录一条检索需求及必要、允许和禁止镜头。
- `edit_request.template.json` 记录一条自动剪辑需求及必须保留和禁止带入内容。

## 推荐登记顺序

1. 复制视频模板并填写 `video_id`、`source_id`、`family_id`、许可证、SHA-256 和媒体信息。
2. 先把视频放入 `dev`，完成开发标注和流程检查。
3. 使用来源族划分 `validation` 和 `test`，禁止同一 `family_id` 跨 split。
4. 依据四个 JSON 模板逐行完成三层人工标注，填写标注文件路径。
5. 先运行清单检查，再运行三层文件检查。
6. 所有正式数据完成后把清单状态改为 `locked`，执行 `--locked` 检查。

如果媒体已经在本机，可以直接使用 `python scripts/register_evaluation_video.py` 自动填写媒体属性和 SHA-256。登记工具只修改清单，不复制或上传原始视频。

当前 `planning` 清单允许使用文件名含 `pending` 的占位路径。占位路径不代表标注已完成，运行正式文件检查时应去掉 `--allow-pending`。

```powershell
python scripts/validate_evaluation_manifest.py data/evaluation/manifest.json --planning --annotations
python scripts/validate_evaluation_annotations.py data/evaluation/manifest.json --allow-pending
```

正式标注完成后运行以下命令。它会检查时间范围、重复 ID、镜头引用、字幕文本、检索集合和剪辑需求片段。

```powershell
python scripts/validate_evaluation_annotations.py data/evaluation/manifest.json
python scripts/validate_evaluation_manifest.py data/evaluation/manifest.json --locked
```

登记脚本示例，路径和来源说明必须替换为真实值。

```powershell
python scripts/register_evaluation_video.py `
  --path E:/evaluation/oral_001.mp4 `
  --video-id oral_001 --source-id source_001 --family-id family_001 `
  --category oral --split dev `
  --license "公开许可或自拍" --provenance "公开页面或拍摄记录" `
  --shot-annotation-path annotations/shots/oral_001.jsonl `
  --subtitle-annotation-path annotations/subtitles/oral_001.jsonl `
  --retrieval-annotation-path annotations/retrieval/oral_001.jsonl `
  --edit-request-annotation-path annotations/edit_requests/oral_001.jsonl
```

登记脚本会拒绝重复 `video_id`、跨 split 的 `family_id`、不支持的媒体扩展名和没有视频流的文件。登记后仍需人工核对许可证、标题、噪声等级和三层标注内容。

