# 论文级评测数据目录

本目录只保存论文评测所需的脱敏清单、标注格式和实验记录。原始视频、音频、抽取帧、缓存和成片保留在本机，不提交到仓库。

- `manifest.json` 是数据集唯一清单入口。
- 当前工程状态和后续锁定闸门见 [`docs/项目当前状态-20261226.md`](../../docs/项目当前状态-20261226.md)。
- 可用 `python scripts/register_evaluation_video.py` 从本地媒体自动计算 SHA-256 并登记媒体属性，脚本不会复制视频。
- 当前清单处于 `planning` 状态，已登记 5 段新下载的 Wikimedia Commons 候选素材。它们仍未完成三层人工标注，不能进入论文正式测试。
- 真实数据填入后先执行 `python scripts/validate_evaluation_manifest.py data/evaluation/manifest.json --planning`。
- 完成 100 段、来源族隔离和标注路径后，将 `status` 改为 `locked`，再执行 `python scripts/validate_evaluation_manifest.py data/evaluation/manifest.json --locked`。
- 清单检查同时拒绝相同 `source_id` 或相同媒体 SHA-256 跨 split，避免同一原始来源通过不同文件名进入多个集合。
- 只有锁定后的清单才可以进入论文正式测试。调参应在 `dev` 和 `validation` split 完成。

登记命令示例，路径和来源说明必须替换为真实值。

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

脚本会拒绝重复 `video_id`、跨 split 的 `family_id`、不支持的媒体扩展名和没有视频流的文件。登记后仍需人工核对许可证、标题、噪声等级和三层标注内容。


\r\n