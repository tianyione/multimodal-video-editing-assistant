const { createApp } = Vue;

createApp({
  data() {
    return {
      busy: false,
      message: "",
      messageClass: "",
      health: { status: "loading", visual_provider: "loading" },
      processingStatus: null,
      projectName: "Mixkit 小样本验证",
      project: null,
      selectedFile: null,
      video: null,
      shots: [],
      projectOutput: "",
      searchQuery: "",
      searchOutput: "",
      subtitleText: "[{\"start\":0,\"end\":1.2,\"text\":\"示例字幕\"}]",
      subtitleStatus: "",
      subtitleRows: [],
      scriptSaved: "",
      sourceDuration: 2,
      scriptText: JSON.stringify({
        task: "compose",
        clips: [
          { op: "SELECT", start_seconds: 0, end_seconds: 2 },
          { op: "TRIM", start_seconds: 0, end_seconds: 2 },
          { op: "EXPORT", format: "mp4" }
        ]
      }, null, 2),
      validationOutput: "",
      scriptRenderOutput: "",
      renderOutput: "",
      visualOutput: "",
      framePath: "data/real_samples/results/mixkit_sunset_beach_2168/frames/shot_0001.jpg",
      render: {
        source: "data/baseline/results/oral_01/normalized.mp4",
        target: "data/baseline/results/oral_01/web_trim.mp4",
        start_seconds: 0,
        end_seconds: 2
      }
    };
  },
  async mounted() {
    try {
      this.health = await fetch("/health").then(response => response.json());
    } catch (error) {
      this.setMessage("后端未启动，请先运行 uvicorn。", true);
    }
  },
  methods: {
    setMessage(text, isError = false) {
      this.message = text;
      this.messageClass = isError ? "error" : "ok";
    },
    async request(path, options) {
      const response = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
      const data = await response.json();
      if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data));
      return data;
    },
    async validateScript() {
      this.busy = true;
      try {
        const script = JSON.parse(this.scriptText);
        const data = await this.request("/scripts/validate", { method: "POST", body: JSON.stringify({ script, source_duration: this.sourceDuration }) });
        this.validationOutput = JSON.stringify(data, null, 2);
        this.setMessage(data.valid ? "脚本通过校验。" : "脚本存在需要修正的问题。", !data.valid);
      } catch (error) {
        this.validationOutput = String(error);
        this.setMessage("脚本 JSON 或接口调用失败。", true);
      } finally { this.busy = false; }
    },
    shotWidth(shot) {
      const duration = Math.max(
        Number(this.video && this.video.duration_seconds) || 0,
        ...this.shots.map(item => Number(item.end_seconds) || 0),
        1
      );
      const ratio = Math.max(0.08, (Number(shot.end_seconds) - Number(shot.start_seconds)) / duration);
      return `${Math.min(48, Math.max(8, ratio * 100))}%`;
    },
    selectShot(shot) {
      this.render.start_seconds = Number(shot.start_seconds);
      this.render.end_seconds = Number(shot.end_seconds);
      this.setMessage(`已选择 ${shot.shot_id}，裁剪范围已填入。`, false);
    },
    selectFile(event) {
      this.selectedFile = event.target.files && event.target.files[0] ? event.target.files[0] : null;
    },
    async createProject() {
      this.busy = true;
      try {
        this.project = await this.request("/projects", { method: "POST", body: JSON.stringify({ name: this.projectName }) });
        this.projectOutput = JSON.stringify(this.project, null, 2);
        this.setMessage("项目已创建。", false);
      } catch (error) {
        this.setMessage("项目创建失败。", true);
        this.projectOutput = String(error);
      } finally { this.busy = false; }
    },
    async uploadVideo() {
      if (!this.project || !this.selectedFile) return;
      this.busy = true;
      try {
        const form = new FormData();
        form.append("file", this.selectedFile);
        const response = await fetch(`/projects/${this.project.project_id}/videos`, { method: "POST", body: form });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || JSON.stringify(data));
        this.video = data.video;
        this.projectOutput = JSON.stringify(data, null, 2);
        this.setMessage("视频已保存，可以开始处理。", false);
      } catch (error) {
        this.setMessage("视频上传失败。", true);
        this.projectOutput = String(error);
      } finally { this.busy = false; }
    },
    async processVideo() {
      if (!this.project || !this.video) return;
      this.busy = true;
      try {
        const data = await this.request(`/projects/${this.project.project_id}/videos/${this.video.video_id}/process`, { method: "POST", body: "{}" });
        this.projectOutput = JSON.stringify(data, null, 2);
        const shotData = await this.request(`/projects/${this.project.project_id}/videos/${this.video.video_id}/shots`);
        this.shots = shotData.shots;
        await this.refreshStatus();
        await this.loadSubtitles();
        this.setMessage("视频处理完成，镜头已写入项目状态。", false);
      } catch (error) {
        this.setMessage("视频处理失败，请查看后端错误。", true);
        this.projectOutput = String(error);
      } finally { this.busy = false; }
    },
    async queueProcessVideo() {
      if (!this.project || !this.video) return;
      this.busy = true;
      try {
        const task = await this.request(`/projects/${this.project.project_id}/videos/${this.video.video_id}/process/async`, { method: "POST", body: "{}" });
        this.setMessage(`任务已加入队列：${task.task_id}`, false);
        this.pollTask(task.task_id);
      } catch (error) {
        this.setMessage("任务入队失败。", true);
      } finally { this.busy = false; }
    },
    async pollTask(taskId) {
      try {
        const task = await this.request(`/tasks/${taskId}`);
        this.processingStatus = {
          status: task.status,
          progress: task.progress,
          current_stage: task.status === "success" ? "completed" : "queued_or_running"
        };
        if (task.status === "queued" || task.status === "running") {
          window.setTimeout(() => this.pollTask(taskId), 1000);
          return;
        }
        if (task.status === "success") {
          const shotData = await this.request(`/projects/${this.project.project_id}/videos/${this.video.video_id}/shots`);
          this.shots = shotData.shots;
          await this.loadSubtitles();
          this.setMessage("队列处理完成。", false);
        } else {
          this.setMessage(`队列处理失败：${task.error || "未知错误"}`, true);
        }
      } catch (error) {
        this.setMessage("任务状态读取失败。", true);
      }
    },
    async refreshStatus() {
      if (!this.project || !this.video) return;
      try {
        this.processingStatus = await this.request(`/projects/${this.project.project_id}/videos/${this.video.video_id}/status`);
      } catch (error) {
        this.setMessage("处理状态读取失败。", true);
      }
    },
    async transcribeVideo() {
      if (!this.project || !this.video) return;
      this.busy = true;
      try {
        const data = await this.request(`/projects/${this.project.project_id}/videos/${this.video.video_id}/transcribe`, { method: "POST", body: "{}" });
        this.subtitleStatus = `${data.status}${data.segments === undefined ? "" : `，${data.segments} 条字幕`}`;
        await this.loadSubtitles();
        await this.refreshStatus();
        this.setMessage(data.status === "success_isolated_environment" ? "字幕生成完成。" : data.message || "字幕任务已更新。", false);
      } catch (error) {
        this.subtitleStatus = String(error);
        this.setMessage("字幕生成失败。", true);
      } finally { this.busy = false; }
    },
    async loadSubtitles() {
      if (!this.project || !this.video) return;
      const data = await this.request(`/projects/${this.project.project_id}/videos/${this.video.video_id}/subtitles`);
      this.subtitleRows = data.subtitles || [];
    },
    async searchProject() {
      if (!this.project || !this.searchQuery) return;
      this.busy = true;
      try {
        const data = await this.request(`/projects/${this.project.project_id}/search`, { method: "POST", body: JSON.stringify({ query: this.searchQuery, top_k: 5 }) });
        this.searchOutput = JSON.stringify(data, null, 2);
        this.setMessage(`检索完成，共返回 ${data.results.length} 个候选镜头。`, false);
      } catch (error) {
        this.searchOutput = String(error);
        this.setMessage("镜头检索失败。", true);
      } finally { this.busy = false; }
    },
    async importSubtitles() {
      if (!this.project || !this.video) return;
      this.busy = true;
      try {
        const records = JSON.parse(this.subtitleText);
        const data = await this.request(`/projects/${this.project.project_id}/videos/${this.video.video_id}/subtitles/import`, { method: "POST", body: JSON.stringify({ records }) });
        this.subtitleStatus = `已保存 ${data.subtitles.length} 条字幕，状态为 ${data.status}`;
        this.subtitleRows = data.subtitles || [];
        this.setMessage("字幕已保存。", false);
      } catch (error) {
        this.subtitleStatus = String(error);
        this.setMessage("字幕保存失败。", true);
      } finally { this.busy = false; }
    },
    async saveSubtitle(subtitle) {
      if (!this.project || !this.video) return;
      this.busy = true;
      try {
        await this.request(`/projects/${this.project.project_id}/videos/${this.video.video_id}/subtitles/${subtitle.subtitle_id}`, { method: "PUT", body: JSON.stringify({ text: subtitle.text }) });
        this.setMessage("字幕修改已保存并生成快照。", false);
      } catch (error) {
        this.setMessage("字幕修改失败。", true);
      } finally { this.busy = false; }
    },
    async saveScript() {
      if (!this.project) return;
      this.busy = true;
      try {
        const script = JSON.parse(this.scriptText);
        const data = await this.request(`/projects/${this.project.project_id}/scripts`, { method: "POST", body: JSON.stringify({ script }) });
        this.scriptSaved = `已保存脚本版本 ${data.version}`;
        this.setMessage("剪辑脚本版本已保存。", false);
      } catch (error) {
        this.scriptSaved = String(error);
        this.setMessage("脚本保存失败。", true);
      } finally { this.busy = false; }
    },
    async renderScript() {
      if (!this.video) return;
      this.busy = true;
      try {
        const script = JSON.parse(this.scriptText);
        const source = this.video.source_path || this.video.metadata?.normalized_path;
        if (!source) throw new Error("当前视频还没有可用的本机源路径，请先处理视频。");
        const target = `data/cache/webui_script_render/${this.project.project_id}_${this.video.video_id}.mp4`;
        const shots = Object.fromEntries(this.shots.map(shot => [shot.shot_id, shot]));
        const data = await this.request("/scripts/render", {
          method: "POST",
          body: JSON.stringify({ script, source, target, shots })
        });
        this.scriptRenderOutput = JSON.stringify(data, null, 2);
        this.setMessage("脚本已校验并完成 FFmpeg 导出。", false);
      } catch (error) {
        this.scriptRenderOutput = String(error);
        this.setMessage("脚本导出失败，请先校验脚本和素材路径。", true);
      } finally { this.busy = false; }
    },
    async renderTrim() {
      this.busy = true;
      try {
        const data = await this.request("/render/trim", { method: "POST", body: JSON.stringify(this.render) });
        this.renderOutput = JSON.stringify(data, null, 2);
        this.setMessage("裁剪任务完成。", false);
      } catch (error) {
        this.renderOutput = String(error);
        this.setMessage("裁剪失败，请检查路径和时间范围。", true);
      } finally { this.busy = false; }
    },
    async describeFrame() {
      this.busy = true;
      try {
        const data = await this.request("/visual/describe", { method: "POST", body: JSON.stringify({ frame_paths: [this.framePath] }) });
        this.visualOutput = JSON.stringify(data, null, 2);
        this.setMessage("已生成开发期视觉描述。", false);
      } catch (error) {
        this.visualOutput = String(error);
        this.setMessage("视觉描述失败，请检查关键帧路径。", true);
      } finally { this.busy = false; }
    }
  }
}).mount("#app");

