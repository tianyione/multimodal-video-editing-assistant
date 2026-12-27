const blank = () => ({instruction: "", segments: [], resolution: "720p", fade: 0, mute: false, subtitles: false, remove_pauses:false, target: null});

async function api(path, data, method="POST") {
  const options = {};
  if (data !== undefined) {
    options.method = method;
    if (data instanceof FormData) options.body = data;
    else {
      options.headers = {"Content-Type": "application/json"};
      options.body = JSON.stringify(data);
    }
  }
  const response = await fetch(path, options);
  if (!response.ok) {
    const problem = await response.json().catch(() => ({}));
    throw Error(typeof problem.detail === "string" ? problem.detail : "请检查片段时间、转场和输出参数");
  }
  return response.json();
}

Vue.createApp({
  data() {
    return {
      projects: [], health: {}, pid: "", active: null, results: null, query: "",
      plan: blank(), instruction: "", output: null, saved: null, preview: false,
      requestId: "", captionsOpen: false, editing: null, cueQuery: "", speech: "",
      analysisMode:"speech", analyses:{}, busy: false, error: false, message: "正在打开本地工作台…"
    };
  },
  computed: {
    project() { return this.projects.find(p => p.project_id === this.pid); },
    videos() { return this.project?.videos || []; },
    speechProgress() {
      const v=this.video(this.job?.video) || this.source;
      if (!v) return "";
      const m=v.metadata;
      const speech=m.speech_ranges?.length ? "语音 "+m.speech_ranges.map(([a,b])=>this.time(a)+"–"+this.time(b)).join("、") :
        m.speech_until && "语音 "+this.time(m.speech_until);
      return [speech,m.visual_until && "画面 "+this.time(m.visual_until),m.speech_recovery_ranges?.length && "补识别 "+m.speech_recovery_ranges.length+" 条待复听"].filter(Boolean).join(" · ")+(speech||m.visual_until ? " / "+this.time(v.duration_seconds) : "");
    },
    job() { return this.analyses[this.pid]; },
    pending() { return this.videos.filter(v => v.status !== "success"); },
    ready() { return this.videos.length > 0; },
    versions() { return (this.project?.edit_scripts || []).filter(s => s.metadata?.plan?.segments).reverse(); },
    requests() {
      return Object.values(this.project?.planning_requests || {})
        .filter(r => !r.origin || r.origin.parser === "chat_assisted").reverse();
    },
    selectedRequest() { return this.requests.find(r => r.id === this.requestId); },
    shots() {
      return this.videos.flatMap(v => v.shots.map(s => ({
        video_id: v.video_id, shot_id: s.shot_id, start: s.start_seconds, end: s.end_seconds
      }))).map((s, i) => ({...s, number: i+1}));
    },
    filtered() {
      if (!this.results) return this.shots;
      return this.results.flatMap(r => {
        const s = this.shots.find(s => s.video_id === r.video_id && s.shot_id === r.shot_id);
        if (!s && r.ranges) return r.ranges.map(c=>({...c,video_id:r.video_id}));
        if (!s) return [];
        return r.ranges ? r.ranges.map(c => ({...s,...c})) : [{...s,...r.cue,review:!r.auto_select}];
      });
    },
    source() { return this.video(this.active?.video_id); },
    cues() { return this.source?.subtitles || []; },
    matches() { return this.cues.filter(c => c.text.toLowerCase().includes(this.cueQuery.trim().toLowerCase())); },
    parts() { return this.plan.segments; },
    pauses() { return this.saved?.metadata?.pauses; },
    cuts() { return this.saved?.metadata.pause_suggestions || this.saved?.clips.find(op => op.op === "DELETE_SILENCE")?.cuts || []; },
    duration() {
      if (this.pauses) return this.saved.metadata.duration;
      return this.parts.reduce((sum,p) => sum + p.end - p.start, 0) - Math.max(0,this.parts.length-1)*this.plan.fade;
    },
    base() { return "/projects/" + this.pid; },
    outputUrl() { return this.output ? this.base+"/exports/"+this.output.id : ""; },
    mediaUrl() {
      return this.preview ? this.outputUrl : this.active ? this.base+"/videos/"+this.active.video_id+"/media" : "";
    },
    examples() {
      if (this.videos.some(v => v.subtitles.length)) return ["所有视频，缩短停顿，加字幕", "第1个视频前5秒"];
      return this.videos.length > 1 ? ["所有视频各取3秒", "第2个视频和第1个视频各取3秒，交叉淡化"] :
        ["截取前3秒", "截取00:02到00:05", "截取最后5秒"];
    }
  },
  methods: {
    name(v) { return v?.metadata.original_filename || "本地视频"; },
    video(id) { return this.videos.find(v => v.video_id === id); },
    cover(p) { return this.shots.find(s => s.video_id === p.video_id && (p.shot_id ? s.shot_id === p.shot_id : s.end > p.start)); },
    time(t) {
      const ticks = Math.round(t*10), minutes = Math.floor(ticks/600);
      const prefix = minutes<60 ? String(minutes) : Math.floor(minutes/60)+":"+String(minutes%60).padStart(2,"0");
      return prefix+":"+String(Math.floor(ticks/10)%60).padStart(2,"0")+"."+ticks%10;
    },
    frame(s) { return this.base+"/videos/"+s.video_id+"/frames/"+s.shot_id; },
    async run(action) {
      if (this.busy) return;
      this.busy = true;
      this.error = false;
      try { await action(); }
      catch (e) {
        this.error = true;
        this.message = e.message === "Failed to fetch" ? "本地服务连接中断，请检查服务后刷新页面" : e.message;
      } finally { this.busy = false; }
    },
    remember(id) {
      this.pid = id;
      localStorage.setItem("studioProject",id);
      history.replaceState(null,"",id ? "?project="+id : "/");
    },
    openProject(id) {
      this.remember(id);
      this.captionsOpen = false;
      this.editing = null;
      this.cueQuery = "";
      this.requestId = this.requests[0]?.id || "";
      this.plan = blank();
      this.saved = this.output = this.results = null;
      this.query = this.instruction = "";
      this.preview = this.error = false;
      this.active = this.shots[0] || this.whole(this.videos[0]);
      if (this.versions.length) this.restore(this.versions[0]);
      const job=localStorage.getItem("analysis:"+id);
      if (job && !this.job) this.follow(id,JSON.parse(job)).catch(e=>{this.message=e.message;});
      this.message = this.help();
    },
    whole(v) { return v ? {video_id:v.video_id,start:0,end:v.duration_seconds} : null; },
    help() {
      if (this.pending.length) return "可直接输入时间范围剪辑，按内容检索时再分析";
      if (!this.shots.length) return "导入一个或多个视频，可直接预览或按时间剪辑";
      if (this.videos.some(v => v.metadata.clip_status !== "success")) return "部分素材缺少 CLIP 索引，可按镜头编号或时间剪辑";
      if (this.videos.some(v => v.metadata.asr_status === "failed_isolated_environment")) return "部分音轨转写失败，仍可按画面和时间剪辑";
      return this.output ? "已恢复上次成片，可播放、下载或修改剪辑要求" : "素材已就绪，请输入剪辑要求，或从左侧添加镜头";
    },
    async create(name) {
      const p = await api("/projects",{name});
      this.projects.unshift(p);
      this.openProject(p.project_id);
    },
    newProject() {
      const name = window.prompt("项目名称","我的剪辑");
      if (name?.trim()) this.run(() => this.create(name.trim()));
    },
    async refresh() {
      const updated = await api(this.base);
      const index = this.projects.findIndex(p=>p.project_id===updated.project_id);
      if (index>=0) this.projects.splice(index,1,updated);
    },
    async wait(job) {
      localStorage.setItem("job:"+this.pid,job.task_id);
      for (;;) {
        await new Promise(resolve => setTimeout(resolve,800));
        const task = await api("/tasks/"+job.task_id);
        if (["success","failed"].includes(task.status)) {
          localStorage.removeItem("job:"+this.pid);
          await this.refresh();
          if (task.status === "failed") throw Error(task.error);
          return task.result;
        }
      }
    },
    upload(event) {
      const files = Array.from(event.dataTransfer?.files || event.target.files);
      this.$refs.files.value = "";
      if (!files.length) return;
      this.run(async () => {
        if (!this.pid) await this.create(files[0].name.replace(/\.[^.]+$/,""));
        this.results = null;
        for (const file of files) {
          this.message = "正在上传 "+file.name;
          const data = new FormData();
          data.append("file",file);
          await api(this.base+"/videos"+(this.speech ? "?speech="+this.speech : ""),data);
          await this.refresh();
        }
        this.watch(this.whole(this.videos.at(-1)));
        this.message = this.help();
      });
    },
    pauseAnalysis() {
      this.run(async()=>{
        await api(this.base+"/videos/"+this.job.video+"/pause",{});
        this.message="当前分段结束后暂停，重新分析可继续";
      });
    },
    async analyze() {
      const id=this.pid, mode=this.analysisMode, video=this.source?.video_id;
      if(this.job || !this.source) return;
      this.analyses[id]={label:"正在排队"};
      try {
        const url=this.base+"/videos/"+this.source.video_id+"/process/async?mode="+mode;
        const task=await api(url,{});
        await this.follow(id,{task_id:task.task_id,mode,video});
      } catch(e) {
        if(id===this.pid) {this.message=e.message; this.error=true;}
      } finally {delete this.analyses[id];}
    },
    async follow(id,job) {
      const key="analysis:"+id;
      localStorage.setItem(key,JSON.stringify(job));
      this.analyses[id]={...job,label:({speech:"转写语音",visual:"分析画面",full:"完整分析"})[job.mode]};
      try {
        for(;;) {
          const task=await api("/tasks/"+job.task_id);
          if (id===this.pid && this.analyses[id]) {
            this.analyses[id].progress = task.progress;
            this.analyses[id].current_stage = task.current_stage || task.task_type || "处理中";
          }
          if(id===this.pid) await this.refresh();
          if(task.status==="failed") throw Error(task.error);
          if(task.status==="success") {
            if(id===this.pid) {
              this.results=null;
              this.message=task.result.paused?"已暂停，重新分析可继续":task.result.asr_status==="skipped_no_audio"?"没有音轨，仍可剪辑画面":"后台任务完成，可检索或继续剪辑";
            }
            return task.result;
          }
          await new Promise(resolve=>setTimeout(resolve,1500));
        }
      } finally {localStorage.removeItem(key);delete this.analyses[id];}
    },
    watch(s) {
      this.$refs.player?.pause();
      if (s.video_id !== this.active?.video_id) {
        this.editing = null;
        this.cueQuery = "";
      }
      this.preview = false;
      this.active = s;
      this.$nextTick(this.locate);
    },
    stopAtEnd(event) {
      const player = event.target;
      if (!this.preview && this.active && !player.paused && player.currentTime >= this.active.end) {
        player.pause();
      }
    },
    locate() {
      const player = this.$refs.player;
      if (player && !this.preview && this.active && player.readyState) player.currentTime = this.active.start;
    },
    mediaError() { this.message = "浏览器无法播放，可尝试完整分析转码或直接按时间导出"; this.error = true; },
    search() {
      this.run(async () => {
        this.message = "正在检索镜头…";
        this.results = await api(this.base+"/candidates?q="+encodeURIComponent(this.query));
        this.message = this.results.some(r => r.auto_select)
          ? "点击候选画面查看原片，点击 ＋ 加入时间轴"
          : "未找到可信匹配。相似镜头仅供人工查看，请换用原片对白或场景关键词";
      });
    },
    changed() {
      this.error = this.preview = false;
      this.plan.target = null;
      this.saved = this.output = null;
      this.message = "时间轴已修改，请保存版本或重新渲染";
    },
    validatePlan() {
      this.run(async () => {
        this.message = "正在校验剪辑脚本和时间轴…";
        this.saved = await api(this.base+"/timeline/inspect", this.plan);
        this.message = "方案校验通过，可保存版本或渲染成片";
      });
    },
    inspectPauses() {
      this.run(async () => {
        this.message = "正在本机检测语音和低音量间隙…";
        this.saved = await api(this.base+"/timeline/inspect", this.plan);
        this.message = this.cuts.length ? "点击时间回听原声，已勾选的停顿将缩短。相同素材重复使用时同步生效。" :
          "未发现可安全缩短的停顿，保留原时长";
      });
    },
    setPause(c) {
      const keep = this.plan.keep_pauses || [];
      const video_id = this.parts[c.segment-1].video_id;
      this.plan.keep_pauses = c.kept
        ? keep.filter(k => k.video_id!==video_id || k.start!==c.start || k.end!==c.end)
        : [...keep, {video_id, start:c.start, end:c.end}];
      this.changed();
      this.inspectPauses();
    },
    hearCut(c) {
      const p = this.parts[c.segment-1];
      this.watch({...p, start:Math.max(p.start,c.start-1), end:Math.min(p.end,c.end+1)});
      this.$nextTick(() => this.$refs.player?.play().catch(()=>{}));
    },
    cuePart(c) {
      const start = c.start_seconds, end = c.end_seconds;
      const shot = this.shots.find(s => s.video_id === this.source.video_id && s.start <= start && s.end > start);
      return {video_id:this.source.video_id,shot_id:shot?.shot_id,start,end,text:c.text};
    },
    editCue(c) {
      const start = Number((this.preview ? 0 : this.$refs.player?.currentTime || 0).toFixed(3));
      this.editing = c ? {...c} : {start_seconds:start,end_seconds:Math.min(start+2,this.source.duration_seconds),text:""};
    },
    saveCue(remove=false) {
      const edit = this.editing;
      if (remove && !window.confirm("删除这条原片字幕？已导出的成片不会改变。")) return;
      this.run(async () => {
        const records = this.cues.filter(c => c.subtitle_id !== edit.subtitle_id).map(c =>
          ({start:c.start_seconds,end:c.end_seconds,text:c.text,style:c.style,words:c.words}));
        if (!remove) {
          if (![edit.start_seconds, edit.end_seconds].every(Number.isFinite) || !edit.text.trim())
            throw Error("请填写有效时间和字幕内容");
          records.push({start:edit.start_seconds,end:edit.end_seconds,text:edit.text.trim(),style:edit.style || "default"});
        }
        records.sort((a,b) => a.start-b.start);
        const endpoint = this.base+"/videos/"+this.source.video_id+"/subtitles";
        if (edit.subtitle_id && !remove) {
          await api(endpoint+"/"+edit.subtitle_id, {
            text:edit.text.trim(),start_seconds:edit.start_seconds,end_seconds:edit.end_seconds
          },"PUT");
        } else {
          await api(endpoint+"/import",{records});
        }
        await this.refresh();
        this.editing = this.results = null;
        if (!this.output) this.saved = null;
        this.cueQuery = "";
        this.message = "已更新原片字幕和检索文本。已导出版本保持原样，重新渲染后生效。";
      });
    },
    add(s) {
      this.parts.push({video_id:s.video_id,shot_id:s.shot_id,start:s.start,end:s.end,label:s.text?.slice(0,100) || (s.number ? "镜头 "+s.number : this.name(this.video(s.video_id)).slice(0,100))});
      if (s.text) this.plan.subtitles = true;
      this.changed();
      this.watch(s);
    },
    remove(i) {
      this.parts.splice(i,1);
      if (this.parts.length < 2) this.plan.fade = 0;
      this.changed();
    },
    move(i,offset) {
      this.parts.splice(i+offset,0,this.parts.splice(i,1)[0]);
      this.changed();
    },
    restore(script) {
      this.editing = null;
      this.saved = script;
      this.plan = JSON.parse(JSON.stringify(script.metadata.plan));
      this.instruction = this.plan.instruction;
      this.active = this.parts[0];
      this.output = script.metadata.output || null;
      this.preview = Boolean(this.output);
      this.$nextTick(this.locate);
    },
    restoreVersion(event) {
      const script = this.versions.find(s => String(s.version) === event.target.value);
      if (script) {
        this.restore(script);
        this.message = "已打开版本 V"+script.version;
        this.error = false;
      }
      event.target.value = "";
    },
    sourceLabel(script) {
      const meta = script.metadata;
      if (meta.parser === "chat_assisted") return "对话代拟";
      if (meta.parser === "language_model") return meta.model;
      return "本地规则";
    },
    requestState(record) {
      return {ready:"已回复", pending:"待处理", clarify:"需补充"}[record.status];
    },
    instructionBody() {
      return {instruction:this.instruction, current:this.parts.length ? this.plan : null};
    },
    ask() {
      this.run(async () => {
        const record = await api(this.base+"/requests", this.instructionBody());
        await this.refresh();
        this.requestId = record.id;
        this.message = "已保存在本机。请在 Codex 对话中发送「处理剪辑请求 "+record.id+"」，收到答复后点击「查看回复」。";
      });
    },
    readReply() {
      this.run(async () => {
        const result = await api(this.base+"/requests/"+this.requestId);
        await this.refresh();
        if (result.script) {
          this.restore(result.script);
          this.message = "已载入对话代拟方案。请核对时间轴，再保存或渲染。";
        } else {
          this.message = result.request.question || "请在 Codex 对话中发送「处理剪辑请求 "+this.requestId+"」。";
        }
      });
    },
    async prepareRange(video) {
      const id=this.pid, original=this.instruction, plan=JSON.stringify(this.plan);
      this.analyses[id]={label:"核对字幕区间",video};
      try {
        const task=await api(this.base+"/plan/prepare",this.instructionBody());
        if(task.task_id) {
          this.message="正在转写指定时间段，仍可按时间剪辑";
          const result=await this.follow(id,{task_id:task.task_id,mode:"speech",video});
          if(result.paused) return;
        }
        if(this.pid===id && this.instruction===original && JSON.stringify(this.plan)===plan) this.generate(true);
      } catch(e) {
        if(this.pid===id) {this.error=true;this.message=e.message;}
      } finally {delete this.analyses[id];}
    },
    generate(prepared=false) {
      const v=this.videos.length===1 && this.videos[0];
      const text=this.instruction.trim();
      if(prepared!==true && v && !this.job && /字幕/.test(text) && /到|至|[-~—]|开始/.test(text) && /\d/.test(text)) {
        this.prepareRange(v.video_id);
        return;
      }
      if(v && !this.job && !v.shots.length && !/对白|发言|对话|提到/.test(text) &&
         /镜头|画面|空镜/.test(text) && !/到.*秒|[:：]|分钟/.test(text)) {
        this.analysisMode="visual";
        this.message="已启动画面分析，可先浏览已发布的镜头，再生成方案";
        this.analyze();
        return;
      }
      if(v && !this.job && v.metadata.has_audio && !v.subtitles.length &&
         /对白|发言|谈到|提到|说到|讲到|对话/.test(text) && v.metadata.asr_status!=="success_isolated_environment") {
        this.analysisMode="speech";
        this.message="正在按需转写，已有字幕可随时检索，完成后请重新生成方案";
        this.analyze();
        return;
      }
      this.run(async () => {
        this.message = "正在解析要求，检索候选镜头并校验时间…";
        this.restore(await api(this.base+"/plan",this.instructionBody()));
        this.message = this.saved.metadata.fallback || this.saved.metadata.warning || "方案已生成，请核对候选画面、顺序和时长，确认后点击「渲染并预览」";
      });
    },
    submit(render) {
      this.run(async () => {
        if (this.instruction !== this.plan.instruction) throw Error("剪辑要求已修改，请先重新生成方案，或恢复原指令");
        this.message = render ? "FFmpeg 正在渲染成片，完成后将打开预览…" : "正在保存版本…";
        const res = await api(this.base+(render?"/exports":"/timeline"),this.plan);
        const script = render ? await this.wait(res) : res;
        if (!render) await this.refresh();
        this.restore(script);
        this.message = "已保存版本 V"+script.version+(render?" · 成片已就绪，可播放或下载":"");
      });
    }
  },
  mounted() {
    this.run(async () => {
      this.health = await api("/health");
      this.projects = (await api("/projects")).projects;
      const id = new URLSearchParams(location.search).get("project") || localStorage.getItem("studioProject");
      const chosen = this.projects.find(p => p.project_id === id) || this.projects.find(p => p.edit_scripts.some(s => s.metadata?.output));
      this.openProject(chosen?.project_id || "");
      const key = "job:"+this.pid;
      if (localStorage.getItem(key)) {
        this.message = "正在恢复后台任务…";
        try { await this.wait({task_id:localStorage.getItem(key)}); }
        finally { localStorage.removeItem(key); this.openProject(this.pid); }
      }
    });
  }
}).mount("#app");
