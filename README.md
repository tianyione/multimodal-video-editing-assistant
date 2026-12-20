# 基于多模态理解和 WebUI 的音视频剪辑智能助手

本项目面向口播、访谈和风景视频，提供素材归一化、镜头切分、关键帧提取、字幕处理、镜头检索、Edit Script 校验和 FFmpeg 导出能力。

## 本地剪辑工作台

在项目根目录运行 `python scripts/start_studio.py`，打开 [工作台](http://127.0.0.1:8000/)。
导入视频后输入“所有视频各取 3 秒，交叉淡化，导出 720p”，生成方案并核对时间轴，点击“渲染并预览”后可下载 MP4。
本地模型、指令范围和验收步骤见 [前端说明](frontend/README.md)。

## 项目主链

```text
上传视频 → 格式归一化 → 镜头切分 → 关键帧与语音识别
→ 画面描述和特征提取 → 镜头索引 → 自然语言检索
→ Edit Script → 静态校验 → FFmpeg 渲染 → 导出成片
```

## 目录说明

| 目录或文件 | 作用 |
|---|---|
| `backend/` | FastAPI、领域模型、感知服务、脚本校验和渲染编译 |
| `frontend/` | Vue3 剪辑工作台与调试页 |
| `configs/` | 默认配置和隔离 ASR 环境定义 |
| `data/` | 脱敏后的工程结果和实验记录，原始媒体不提交 |
| `docs/` | 阶段记录、方案说明和工作流图 |
| `scripts/` | 环境检查、基线运行和阶段实验入口 |
| `需求规格说明书.md` | 系统需求和验收口径 |

## 当前阶段

- 已完成 FFmpeg 归一化、TransNet V2、PySceneDetect、代表帧提取和 FAISS 工程索引。
- 已完成 6 段真实画面样本验证。
- 另完成 2 段带音频视频的隔离环境 Faster-Whisper 验证。
- Edit Script 五类静态校验和 FFmpeg 参数编译链路已具备。
- 新增 `POST /scripts/render`，可将通过校验的 Edit Script 编译并真实执行为 FFmpeg 成片，已有两段拼接冒烟记录。
- 阶段 2 已加入 OpenCLIP 图像/文本向量、双 FAISS 索引和按视频类型自适应融合检索。
- 已用本地 OpenAI ViT-B/32 权重完成 6 段样本的真实 CLIP 编码、512 维索引落盘和 4 条开发查询验证。
- 已修复 Anaconda 主环境中的 Faster-Whisper/CTranslate2 原生崩溃。主环境 `vs2015_runtime 14.44.35208` 已通过同一模型和音频的转写验证。
- 已增加含噪 ASR 工程冒烟脚本 `scripts/run_asr_noisy_smoke.py`，公开英文开发样本在隔离环境输出 5 个片段，结果不作为字错率指标。
- 当前测试为 `36 passed`。
- 阶段 2 的正式 CLIP 运行需要设置 `VIDEO_ASSISTANT_ENABLE_CLIP=1`，建议同时设置本地权重路径和 `VIDEO_ASSISTANT_CLIP_OFFLINE=1`，避免评测时自动下载模型。
- 云端视觉接口、完整自然语言剪辑指令、正式五区 WebUI 和论文级指标实验仍在后续阶段。
- 处理接口支持显式设置 `VIDEO_ASSISTANT_RUN_ISOLATED_ASR=1`，将隔离环境字幕写回镜头文本和项目产物；默认仍保持关闭，避免长任务意外占用资源。
- WebUI 已验证多素材导入、中文规则指令、场景检索、可编辑时间轴、版本恢复、成片预览和下载。调试页另有字幕生成与单条编辑。
- 已增加本地单 worker 任务队列，支持异步处理入口和任务状态查询，避免低内存设备并行加载多个处理任务。

## 快速检查

```powershell
python scripts/check_skeleton.py
python scripts/check_environment.py
python -m pytest -q backend/tests
python -m compileall -q backend scripts
python scripts/run_stage1_real_perception.py
$env:VIDEO_ASSISTANT_RUN_ISOLATED_ASR = "1"
python scripts/check_asr_pipeline_integration.py
$env:VIDEO_ASSISTANT_ENABLE_CLIP = "1"
python scripts/run_stage2_clip_retrieval.py
```

大陆网络环境下可以先用分段镜像下载脚本获取 OpenAI ViT-B/32 权重。脚本默认使用 `hf-mirror.com`，并发分段下载后校验官方 SHA-256，权重保存到被 `.gitignore` 排除的 `models/clip/`。

```powershell
python scripts/download_clip_weights.py --workers 8
$env:VIDEO_ASSISTANT_CLIP_PRETRAINED = (Resolve-Path models/clip/ViT-B-32.pt).Path
$env:VIDEO_ASSISTANT_CLIP_CHECKPOINT = (Resolve-Path models/clip/ViT-B-32.pt).Path
$env:VIDEO_ASSISTANT_CLIP_OFFLINE = "1"
$env:VIDEO_ASSISTANT_ENABLE_CLIP = "1"
$env:VIDEO_ASSISTANT_CLIP_DEVICE = "cpu"
python scripts/run_stage2_clip_retrieval.py
```

阶段一记录见 `docs/阶段1真实感知实测记录-20261218.md`。
阶段二记录见 `docs/阶段2检索实现记录.md`。

## 工作流图

- `docs/当前项目工作流与缺口.png`
- `docs/当前项目工作流与缺口.svg`
- `docs/当前项目工作流与缺口说明.md`

图中用颜色区分已有工程证据、部分完成项和当前缺口。阶段 0 和阶段 1 结果用于工程验证，不能直接填写论文目标指标。

## 仓库同步边界

仓库只保留源码、测试、配置模板、文档和脱敏后的 JSON 结果。原始视频、音频、缓存、抽取帧、环境密钥和本机配置由 `.gitignore` 排除。

- 已新增 3 个多镜头真实开发样本，共 7 个镜头，并完成 4 条人工标注查询的优化前后对比。当前开发样本 Top-1 从 25% 提升到 100%，MRR 从 0.521 提升到 1.000。
- 已扩展 6 段真实开发素材，共 24 个镜头和 5 条人工标注查询。扩展集上原始 CLIP 排序 Top-1 为 0%、Top-5 为 20%、MRR 为 0.1356，加入融合重排后分别为 100%、100% 和 1.0000。该结果仍属于工程开发样本。
- 改写查询集复测后，Top-1 由 20% 提升到 60%，Top-5 由 20% 提升到 60%，MRR 由 0.2706 提升到 0.6174。改写查询集仍属于工程开发样本，不能填写论文指标。
