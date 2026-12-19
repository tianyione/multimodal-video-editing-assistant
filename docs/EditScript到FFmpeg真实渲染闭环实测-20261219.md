# Edit Script 到 FFmpeg 真实渲染闭环实测（2026-12-19）

## 目的

验证结构化 Edit Script 经过静态校验和 FFmpeg 参数编译后，能够在本机真实执行并生成可探测的 MP4 文件。该记录属于工程冒烟，不用于填写开题报告中的导出性能指标。

## 测试脚本

输入使用阶段 0 已归一化的开发样本：

```text
data/baseline/results/oral_01/normalized.mp4
```

脚本包含两个片段：

1. 选择 0.0—1.2 秒并执行 TRIM
2. 选择 2.0—3.4 秒并执行 TRIM
3. 使用 CONCAT 拼接
4. 导出为 MP4，缩放到 720p

实际执行链路为：

```text
Edit Script
  → validate_edit_script
  → compile_edit_script
  → FFmpeg filter_complex concat
  → ffprobe 复核输出
```

## 实测结果

| 项目 | 结果 |
|---|---|
| 渲染状态 | ✅ `success` |
| 输出文件 | `data/cache/render_smoke/edit_script_concat.mp4` |
| 输出时长 | 2.600 秒 |
| 输出大小 | 26,421 字节 |
| FFmpeg 参数 | ✅ 生成并执行 |
| 输出可探测性 | ✅ `ffprobe` 返回有效时长 |
| 论文导出性能指标 | ⚠️ 未评测 |

## API 验证

新增接口：

```text
POST /scripts/render
```

接口内部固定执行以下步骤：

- 从请求中读取结构化脚本、源文件和目标文件
- 使用现有五类静态校验
- 通过 `compile_edit_script` 生成参数
- 使用参数数组调用 FFmpeg，不经过 shell 拼接
- 检查输出文件存在且大小大于 0
- 使用 `ffprobe` 检查输出时长大于 0

当前接口不接收大模型生成的原始 FFmpeg 命令，符合任务书中“自然语言 → Edit Script → 静态校验 → FFmpeg”的约束。

## 限制

- 本次使用的是阶段 0 开发样本，不属于论文 100 段测试集。
- 本次验证只覆盖无字幕烧制的两段拼接，字幕、转场、静音删除和长视频性能仍需单独验证。
- 2.6 秒输出时长只用于验证闭环，不代表“1 分钟成片 1 分钟内导出”的目标值已经达标。

