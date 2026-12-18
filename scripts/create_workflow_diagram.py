from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs"
OUT.mkdir(exist_ok=True)

FONT_PATH = Path(r"C:\Windows\Fonts\msyh.ttc")


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_PATH), size)


def draw_wrapped(draw, xy, text, fnt, fill, width, line_gap=6):
    x, y = xy
    words = list(text)
    line = ""
    lines = []
    for ch in words:
        test = line + ch
        if draw.textbbox((0, 0), test, font=fnt)[2] <= width or not line:
            line = test
        else:
            lines.append(line)
            line = ch
    if line:
        lines.append(line)
    for item in lines:
        draw.text((x, y), item, font=fnt, fill=fill)
        y += fnt.size + line_gap
    return y


def rounded(draw, box, fill, outline, radius=24, width=3):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def arrow(draw, start, end, color="#64748B", width=6):
    x1, y1 = start
    x2, y2 = end
    draw.line((x1, y1, x2, y2), fill=color, width=width)
    ah = 16
    draw.polygon([(x2, y2), (x2 - ah, y2 - ah // 2), (x2 - ah, y2 + ah // 2)], fill=color)


def main():
    W, H = 1900, 1280
    img = Image.new("RGB", (W, H), "#F8FAFC")
    d = ImageDraw.Draw(img)

    title = font(44)
    subtitle = font(23)
    section = font(28)
    body = font(21)
    small = font(18)
    tiny = font(16)

    d.text((70, 42), "基于多模态理解和 WebUI 的音视频剪辑智能助手", font=title, fill="#0F172A")
    d.text((72, 102), "当前项目工作流与缺口总览（截至 2026-12-18）", font=subtitle, fill="#475569")
    d.text((72, 145), "主链从左到右，颜色表示当前证据状态。红色缺口会阻断论文级完整验收。", font=small, fill="#64748B")

    # Legend
    legend = [("#DCFCE7", "#166534", "已  已有工程证据"), ("#FEF3C7", "#92400E", "部分  部分完成 / 需补实测"), ("#FEE2E2", "#991B1B", "缺  尚未完成")]
    lx, ly = 1260, 54
    for fill, fg, label in legend:
        rounded(d, (lx, ly, lx + 28, ly + 28), fill, fill, 8, 1)
        d.text((lx + 38, ly + 1), label, font=small, fill=fg)
        lx += 205

    # Main pipeline
    d.text((72, 205), "一、主工作流", font=section, fill="#0F172A")
    boxes = [
        ("1  接入", "部分", "视频上传 / 预览\nFFmpeg 归一化\n16 kHz 音频 + H.264", "#FEF3C7", "#92400E"),
        ("2  感知", "部分", "TransNet V2 + PySceneDetect\n关键帧与代表帧\nFaster-Whisper 隔离环境冒烟", "#FEF3C7", "#92400E"),
        ("3  表示", "部分", "镜头描述接口\nCLIP 适配器 + 双 FAISS 索引\n真实权重小样本已跑通", "#FEF3C7", "#92400E"),
        ("4  检索", "部分", "CLIP 文本 / 图像融合\n按视频类型自适应权重\nTop-5 指标未评测", "#FEF3C7", "#92400E"),
        ("5  决策", "部分", "自然语言 → Edit Script\n五类静态校验\nLLM 解析接口未配置", "#FEF3C7", "#92400E"),
        ("6  执行", "部分", "脚本 → FFmpeg 参数\n单片段 / concat 冒烟\n完整导出链待联调", "#FEF3C7", "#92400E"),
    ]
    x0, y0, bw, bh, gap = 72, 265, 270, 210, 35
    for i, (heading, status, text, fill, fg) in enumerate(boxes):
        x = x0 + i * (bw + gap)
        rounded(d, (x, y0, x + bw, y0 + bh), fill, fg, 24, 3)
        d.text((x + 18, y0 + 18), heading, font=section, fill="#0F172A")
        d.text((x + bw - 52, y0 + 16), status, font=font(26), fill=fg)
        draw_wrapped(d, (x + 18, y0 + 74), text.replace("\n", "；"), body, "#334155", bw - 36)
        if i < len(boxes) - 1:
            arrow(d, (x + bw + 6, y0 + bh // 2), (x + bw + gap - 8, y0 + bh // 2))

    # Loop / state lane
    d.text((72, 525), "二、贯穿全链路的状态与产物", font=section, fill="#0F172A")
    lane = [
        ("项目状态", "部分", "run_id、输入 SHA-256、阶段耗时、缓存键、快照已接入", "#FEF3C7", "#92400E"),
        ("统一产物", "已", "artifact_manifest / preflight_report / experiment_record 已落盘", "#DCFCE7", "#166534"),
        ("双通道编辑", "部分", "镜头、字幕、脚本共享模型已建，正式时间轴交互未完成", "#FEF3C7", "#92400E"),
        ("可回溯闭环", "部分", "快照基础已有，撤销 / 重做 / 长任务回看仍待补齐", "#FEF3C7", "#92400E"),
    ]
    x, y, lw, lh, lg = 72, 580, 405, 118, 25
    for i, (heading, status, text, fill, fg) in enumerate(lane):
        xx = x + i * (lw + lg)
        rounded(d, (xx, y, xx + lw, y + lh), fill, fg, 20, 3)
        d.text((xx + 18, y + 15), f"{heading}  {status}", font=section, fill="#0F172A")
        draw_wrapped(d, (xx + 18, y + 57), text, small, "#334155", lw - 36, 3)

    # Bottom panels
    d.text((72, 755), "三、现在最缺的部分（已直接接在流程后面）", font=section, fill="#0F172A")
    panels = [
        ("A  多模态能力", "部分", ["CLIP 适配器与双索引已接入", "真实权重已完成 6 段小样本", "云端视觉 API / Qwen3-VL 未配置"], "#FEF3C7", "#92400E"),
        ("B  字幕与真实数据", "部分", ["中文、噪声、真实 MP4 ASR 仍需实测", "约 40 段开发验证集未完成", "100 段三层标注集未完成"], "#FEF3C7", "#92400E"),
        ("C  WebUI 产品化", "部分", ["正式五区界面未完成", "镜头时间轴、任务进度未完成", "异常处理与生产部署未完成"], "#FEF3C7", "#92400E"),
        ("D  论文级验收", "缺", ["F1 / 转场召回 / 字错率", "Top-5 命中率 / 编译成功率", "吞吐、资源、稳定性对照实验"], "#FEE2E2", "#991B1B"),
    ]
    px, py, pw, ph, pg = 72, 810, 420, 325, 30
    for i, (heading, status, items, fill, fg) in enumerate(panels):
        xx = px + i * (pw + pg)
        rounded(d, (xx, py, xx + pw, py + ph), fill, fg, 24, 3)
        d.text((xx + 20, py + 20), f"{heading}  {status}", font=section, fill="#0F172A")
        yy = py + 90
        for item in items:
            d.ellipse((xx + 24, yy + 9, xx + 36, yy + 21), fill=fg)
            yy = draw_wrapped(d, (xx + 52, yy), item, body, "#334155", pw - 74, 5) + 16

    footer = "当前判断：真实 CLIP 小样本已跑通；数据评测、云端视觉和产品化 WebUI 仍未闭环。"
    d.text((72, 1190), footer, font=subtitle, fill="#0F172A")
    d.text((72, 1230), "图中“已完成”只表示代码或工程冒烟证据，不等同于论文指标已达标。", font=small, fill="#64748B")

    png = OUT / "当前项目工作流与缺口.png"
    svg = OUT / "当前项目工作流与缺口.svg"
    img.save(png, optimize=True)
    # 生成一个不依赖 PNG 的纯 SVG，方便在 GitHub 页面直接预览。
    def svg_text(x, y, text, size, color="#334155", weight="400"):
        return f'<text x="{x}" y="{y}" font-family="Microsoft YaHei, SimHei, sans-serif" font-size="{size}px" fill="{color}" font-weight="{weight}">{escape(text)}</text>'

    def svg_box(x, y, w, h, fill, stroke, radius=24):
        return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="3"/>'

    def svg_lines(x, y, lines, size=21, color="#334155", gap=31):
        parts = []
        for idx, line in enumerate(lines):
            parts.append(svg_text(x, y + idx * gap, line, size, color))
        return "".join(parts)

    s = ['<svg xmlns="http://www.w3.org/2000/svg" width="1900" height="1280" viewBox="0 0 1900 1280">']
    s.append('<rect width="1900" height="1280" fill="#F8FAFC"/>')
    s.append(svg_text(70, 86, "基于多模态理解和 WebUI 的音视频剪辑智能助手", 44, "#0F172A", "700"))
    s.append(svg_text(72, 136, "当前项目工作流与缺口总览（截至 2026-12-18）", 23, "#475569"))
    s.append(svg_text(72, 174, "主链从左到右，颜色表示当前证据状态。红色缺口会阻断论文级完整验收。", 18, "#64748B"))
    s.append(svg_text(1260, 76, "已  已有工程证据", 18, "#166534"))
    s.append(svg_text(1465, 76, "部分  部分完成 / 需补实测", 18, "#92400E"))
    s.append(svg_text(1690, 76, "缺  尚未完成", 18, "#991B1B"))
    s.append(svg_text(72, 230, "一、主工作流", 28, "#0F172A", "700"))
    svg_boxes = [
        ("1  接入", "部分", ["视频上传 / 预览；FFmpeg", "归一化；16 kHz 音频 + H.264"], "#FEF3C7", "#92400E"),
        ("2  感知", "部分", ["TransNet V2 + PySceneDetect", "关键帧；Faster-Whisper 隔离环境冒烟"], "#FEF3C7", "#92400E"),
        ("3  表示", "部分", ["镜头描述接口；CLIP 适配器", "双 FAISS 索引；真实权重已实测"], "#FEF3C7", "#92400E"),
        ("4  检索", "部分", ["CLIP 文本 / 图像融合", "自适应权重；Top-5 未评测"], "#FEF3C7", "#92400E"),
        ("5  决策", "部分", ["自然语言 → Edit Script；五类校验", "LLM 解析接口未配置"], "#FEF3C7", "#92400E"),
        ("6  执行", "部分", ["脚本 → FFmpeg 参数；单片段 / concat", "完整导出链待联调"], "#FEF3C7", "#92400E"),
    ]
    x0, y0, bw, bh, gap = 72, 265, 270, 210, 35
    for idx, (heading, status, lines, fill, stroke) in enumerate(svg_boxes):
        x = x0 + idx * (bw + gap)
        s.append(svg_box(x, y0, bw, bh, fill, stroke))
        s.append(svg_text(x + 18, y0 + 42, heading, 28, "#0F172A", "700"))
        s.append(svg_text(x + bw - 74, y0 + 42, status, 18, stroke, "700"))
        s.append(svg_lines(x + 18, y0 + 95, lines, 20, "#334155", 38))
        if idx < len(svg_boxes) - 1:
            ax = x + bw + 6
            bx = x + bw + gap - 8
            cy = y0 + bh // 2
            s.append(f'<line x1="{ax}" y1="{cy}" x2="{bx}" y2="{cy}" stroke="#64748B" stroke-width="6"/>')
            s.append(f'<polygon points="{bx},{cy} {bx-16},{cy-8} {bx-16},{cy+8}" fill="#64748B"/>')
    s.append(svg_text(72, 550, "二、贯穿全链路的状态与产物", 28, "#0F172A", "700"))
    lane = [
        ("项目状态", "部分", "run_id、输入 SHA-256、阶段耗时、缓存键、快照已接入", "#FEF3C7", "#92400E"),
        ("统一产物", "已", "artifact_manifest / preflight_report / experiment_record 已落盘", "#DCFCE7", "#166534"),
        ("双通道编辑", "部分", "镜头、字幕、脚本共享模型已建，正式时间轴交互未完成", "#FEF3C7", "#92400E"),
        ("可回溯闭环", "部分", "快照基础已有，撤销 / 重做 / 长任务回看仍待补齐", "#FEF3C7", "#92400E"),
    ]
    for idx, (heading, status, line, fill, stroke) in enumerate(lane):
        x = 72 + idx * 430
        s.append(svg_box(x, 580, 405, 118, fill, stroke, 20))
        s.append(svg_text(x + 18, 620, f"{heading}  {status}", 25, "#0F172A", "700"))
        s.append(svg_text(x + 18, 665, line, 17, "#334155"))
    s.append(svg_text(72, 790, "三、现在最缺的部分（已直接接在流程后面）", 28, "#0F172A", "700"))
    panels = [
        ("A  多模态能力", "部分", ["CLIP 适配器与双索引已接入", "真实权重已完成 6 段小样本", "云端视觉 API / Qwen3-VL 未配置"], "#FEF3C7", "#92400E"),
        ("B  字幕与真实数据", "部分", ["中文、噪声、真实 MP4 ASR 仍需实测", "约 40 段开发验证集未完成", "100 段三层标注集未完成"], "#FEF3C7", "#92400E"),
        ("C  WebUI 产品化", "部分", ["正式五区界面未完成", "镜头时间轴、任务进度未完成", "异常处理与生产部署未完成"], "#FEF3C7", "#92400E"),
        ("D  论文级验收", "缺", ["F1 / 转场召回 / 字错率", "Top-5 命中率 / 编译成功率", "吞吐、资源、稳定性对照实验"], "#FEE2E2", "#991B1B"),
    ]
    for idx, (heading, status, lines, fill, stroke) in enumerate(panels):
        x = 72 + idx * 450
        s.append(svg_box(x, 810, 420, 325, fill, stroke))
        s.append(svg_text(x + 20, 855, f"{heading}  {status}", 26, "#0F172A", "700"))
        s.append(svg_lines(x + 24, 915, ["• " + line for line in lines], 19, "#334155", 66))
    s.append(svg_text(72, 1190, "当前判断：真实 CLIP 小样本已跑通；数据评测、云端视觉和产品化 WebUI 仍未闭环。", 23, "#0F172A"))
    s.append(svg_text(72, 1230, "图中“已完成”只表示代码或工程冒烟证据，不等同于论文指标已达标。", 18, "#64748B"))
    s.append('</svg>')
    svg.write_text("".join(s), encoding="utf-8")
    print(png)
    print(svg)


if __name__ == "__main__":
    main()
