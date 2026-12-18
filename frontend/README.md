# Vue3 最小联调页面

当前页面使用 Vue 3 CDN，暂时不需要安装 Node.js 或前端构建工具。由 FastAPI
在本地服务 `frontend/index.html`，用于联调阶段 0 能力。

- 素材上传与预览
- 镜头缩略图网格
- 字幕文本与时间轴
- 自然语言检索与剪辑指令
- 剪辑预览、校验结果和导出

## 启动

在项目根目录执行：

```powershell
uvicorn backend.app.main:app --reload
```

浏览器打开 `http://127.0.0.1:8000/`。页面中的路径示例指向项目内的阶段 0
样本。当前页面支持健康状态、Edit Script 校验、最小裁剪和开发期视觉描述。

上传、镜头时间轴、自然语言检索和正式云端视觉调用仍在后续阶段实现。

前端状态应与后端 Project、Shot、Subtitle 和 EditScript 保持同一份项目状态。
