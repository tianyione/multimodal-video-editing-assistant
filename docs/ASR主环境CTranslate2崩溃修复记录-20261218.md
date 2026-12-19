# ASR 主环境 CTranslate2 崩溃修复记录

## 1. 问题现象

Anaconda 主环境中的 Faster-Whisper 在进入 CPU 推理时以退出码 `-1073741819` 结束，换算为 Windows 错误 `0xC0000005`，属于原生访问冲突。模型可以加载，但无法完成转写。

## 2. 对照排查

| 环境 | Python | Faster-Whisper | CTranslate2 | 运行库 | 同一模型和音频 |
|---|---:|---:|---:|---|---|
| Anaconda 主环境，修复前 | 3.11.7 | 1.2.1 | 4.5.0 | `vs2015_runtime 14.27.29016` | 崩溃 |
| Python 3.11 干净诊断环境 | 3.11.18 | 1.2.1 | 4.5.0 | 14.44 | 成功 |
| `video-assistant-asr` | 3.9.25 | 1.2.1 | 4.5.0 | 14.44 | 成功 |

主环境修复前实际加载的运行库为：

```text
D:\anaconda\MSVCP140.dll       2020 年文件
D:\anaconda\VCRUNTIME140.dll  2020 年文件
```

隔离环境和干净诊断环境加载的是 14.44 运行库。CTranslate2 的 `ctranslate2.dll`、`libiomp5md.dll` 和 Python 3.11 扩展在主环境与干净诊断环境中哈希一致，因此问题被定位到主环境运行库组合，而不是模型文件或 CTranslate2 文件损坏。

## 3. 修复措施

1. 备份主环境旧版运行库到本机备份目录。
2. 将主环境 `vs2015_runtime` 升级到 `14.44.35208`。
3. 同步安装 `vc14_runtime 14.44.35208` 和 `ucrt 10.0.22621.0`。
4. 未更换 Faster-Whisper、CTranslate2、Whisper 模型或 CPU 推理方案。

## 4. 修复后验证

使用同一份本地模型和同一份音频：

```text
模型：Systran/faster-whisper-tiny，本机缓存
音频：data/baseline/raw/speech_en.wav
参数：CPU、int8、cpu_threads=1、num_workers=1、beam_size=1
```

主环境直接调用成功，输出原始识别文本：

```text
This is a baseline subtitle test.
The system should preserve word timing.
```

通过项目包装函数 `backend/app/services/asr_pipeline.py` 调用成功，输出 4 条按词级时间戳断句的字幕记录和 SRT。之后又用两个公开许可的真实带语音 MP4 做复核，主环境和隔离环境均能完成推理，段数分别为 8/8 和 6/6。两次复核的文本存在局部差异，最大段级时间差约 0.26 秒，说明运行库崩溃已经排除，但跨环境输出尚未达到逐字一致，暂不作为质量指标结论。

修复后检查结果：

- ✅ 主环境同一模型、同一音频转写成功
- ✅ 项目 ASR 包装函数成功
- ✅ 两个真实带语音视频在主环境和隔离环境均完成推理
- ✅ `python -m pytest -q backend/tests`：28 passed
- ✅ `python -m compileall -q backend scripts`：通过

## 5. 当前结论和边界

✅ Anaconda 主环境的 CTranslate2 原生崩溃已修复，根因已定位到旧版 Microsoft Visual C++ 运行库组合。

⚠️ 当前验证证明主环境和隔离环境都可以运行工程调用链，但跨环境转写文本存在局部差异。中文、噪声、大模型和长视频场景下的字错率、时间轴偏差、耗时和内存指标仍未完成。

⚠️ 本记录没有证明所有 Anaconda 原生库组合都不会冲突。后续若升级 PyTorch、NumPy 或运行库，需要重新执行同一模型和音频冒烟测试。

