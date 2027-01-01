# 韩语字幕翻译网站 API 接口说明

供前端 UI 对接。Base URL 本地开发：`http://127.0.0.1:8765`
所有接口返回 JSON（字幕文件接口除外）。无登录鉴权（MVP）。

## 1. 健康检查
`GET /api/health`

返回：
```json
{"ok": true, "transcribe_provider": "mock", "translate_provider": "mock",
 "mock_mode": true, "max_upload_mb": 200, "max_duration_sec": 600}
```
`mock_mode=true` 表示当前是示例数据模式，UI 应明确提示用户。

## 2. 上传视频创建任务
`POST /api/jobs`，`multipart/form-data`，字段名 `file`。

- 支持格式：mp4 / mov / mkv / webm / mp3 / m4a / wav / aac
- 大小上限默认 200MB，时长上限默认 600 秒（10 分钟），超限任务失败并在状态里说明
- 成功返回 `202`：
```json
{"id": "becaaae5f943", "status": "queued"}
```
- 错误：`400` 格式不支持，`413` 文件过大，格式 `{"detail": "..."}`

## 3. 查询任务状态（轮询）
`GET /api/jobs/{id}`

建议每 1 秒轮询一次，直到 `status` 为 `done` 或 `failed`。

```json
{
  "id": "becaaae5f943", "filename": "test.mp4", "size_bytes": 120754,
  "status": "done",            // queued | processing | done | failed
  "progress": 100,             // 0-100
  "stage": "done",             // queued|probe|extract_audio|transcribe|translate|done|failed
  "duration_sec": 12.0,
  "transcribe_provider": "mock", "translate_provider": "mock",
  "segments": [
    {"start": 0.0, "end": 3.0, "ko": "안녕하세요…", "zh": "大家好…"}
  ],
  "created_at": 1798757969.0, "finished_at": 1798757969.2
}
```
失败时含 `"error": "原因"`。`segments` 只在 done 时有。
在线查看字幕：直接用 `segments` 渲染列表（start/end 秒数、ko 韩语、zh 中文），
配合 `<video>` 的 currentTime 高亮当前句即可，不必再请求字幕文件。

## 4. 获取/下载字幕文件
`GET /api/jobs/{id}/subtitles?format=srt|vtt|json&lang=bilingual|zh|ko&download=true|false`

- `format`：srt（默认）/ vtt / json（json 返回 segments 数组）
- `lang`：bilingual 双语（默认，中文在上、韩语在下）/ zh 纯中文 / ko 纯韩语
- `download=true` 时带 `Content-Disposition: attachment`，浏览器直接下载
- 任务未完成返回 `409`，任务不存在 `404`

SRT 示例：
```
1
00:00:00,000 --> 00:00:03,000
大家好，谢谢你们今天也来。
안녕하세요, 오늘도 와줘서 고마워요.
```

## 前端对接流程（给 UI 的最小闭环）
1. 用户选文件 → `POST /api/jobs` 拿 id
2. 轮询 `GET /api/jobs/{id}` 显示 progress/stage
3. done 后用 segments 渲染双语字幕列表 + 视频播放高亮
4. 下载按钮链到 subtitles 接口（srt/vtt × 双语/中文/韩语 共 6 种组合）

## 5. 一键导出字幕视频（字幕烧录进画面）
像 B 站大粉 UP 物料翻译：字幕直接压进视频画面，导出 mp4 可直接投稿。
原视频保留在 `data/uploads/{id}.*`，导出用它烧录。

`POST /api/jobs/{id}/export-video`，JSON body（字段均可省略）：
```json
{"lang": "bilingual", "style": "outline", "font": "sans", "weight": "bold",
 "font_size": 100, "position": "bottom", "aspect": "original",
 "include_onscreen": true,
 "segments": [{"start":0,"end":3,"ko":"…","zh":"…"}]}
```
- `lang`：`bilingual` 双语（默认）/ `zh` 仅中文 / `ko` 仅韩文。**双语和仅中文都只烧中文一行**：韩语保留视频原画面自带的韩文，不重复烧我们生成的韩语；双语即「原画面韩文 + 加中文」。只有 `ko` 才烧生成的韩语一行。（字幕文件接口第 4 节的 bilingual 不受影响，仍是中韩两行文本）
- `style`：6 种预设 `white_box` 白底黑字/ `black_box` 黑半透明底白字 / `pink_box` 粉底深粉字 / `cyan_glass` 青蓝半透明底白字 / `outline` 白字黑描边（默认） / `yellow_text` 黄字黑描边
- `font`：`sans` 思源黑体 Noto Sans CJK（默认）/ `serif` 思源宋体 Noto Serif CJK
- `weight`：`normal` 常规 / `bold` 粗体（默认）/ `extrabold` 特粗（粗体+横向拉伸/加描边，系统字体只有 Regular/Bold）
- `font_size`：数字百分比 `60`–`200`（默认 100），兼容旧 `small`/`medium`/`large`，按输出画面高度比例缩放
- `include_onscreen`：true 时把画面标注中文小框烧在原韩文标注下方（见第 6 节）；`onscreen` 可选传前端手改后的标注列表
- `position`：`bottom`（默认，中文加在原画面韩文下方、贴近底部，不遮挡原韩文）/ `top`（中文加在画面上方）
- `aspect`：`original` 原比例（默认）/ `vertical` 竖屏 9:16（720×1280 裁切填充）/ `horizontal` 横屏 16:9（1280×720 裁切填充）
- `segments` 可选：前端手改后的字幕，传了就烧这份；不传用任务字幕
- `custom` 可选：自由样式对象，传了就逐字段覆盖 `style` 预设（未传字段取预设值）；同一批字段也可平铺在 body 顶层传，`custom` 优先。字段：
  - `box`：`box` 有框 / `none` 无框
  - `box_color`：框颜色 `#RRGGBB`；`box_opacity`：框不透明度 `0`–`100`；`box_radius`：圆角 `0`–`40`（ASS 底框无真圆角，烧录时以加大内边距近似，网页预览为 CSS 真圆角）
  - `font_color`：字色 `#RRGGBB`；`font_size`：`60`–`200`；`weight`/`font`：同顶层
  - `outline`：`on`/`off` 描边开关；`outline_color`：`#RRGGBB`；`outline_width`：`0`–`6`（有框时 ASS 描边位即框内边距，文字描边不单独绘制，无框时才生效）
  - `shadow`：`on`/`off` 阴影
  - 例：`{"custom":{"box":"none","font_color":"#ffe600","outline":"on","outline_color":"#000000","outline_width":6,"shadow":"on"}}` = 无框黄字粗黑描边。非法字段/取值返回 `400`
- 返回 `202 {"id": "...", "export_status": "queued"}`；任务未 done `409`，参数非法 `400`，已有导出进行中 `409`，纯音频文件导出失败（无视频流）

`GET /api/jobs/{id}/export-video/status` 轮询进度：
```json
{"id":"...","status":"processing","progress":43,"lang":"bilingual",
 "style":"white_box","font_size":"large","position":"bottom","aspect":"original"}
```
`status`: queued | processing | done | failed（failed 带 `error`）；done 带 `width/height/file`。

`GET /api/jobs/{id}/export-video/download`：done 后下载 mp4（H.264+AAC，faststart）；未完成 `409`。

字体：`sans`=Noto Sans CJK SC，`serif`=Noto Serif CJK SC（均含韩文，系统已装 Regular/Bold），部署环境需装 fonts-noto-cjk + fonts-noto-cjk-extra，否则字幕会变豆腐块。

## 6. 画面韩文标注翻译（OCR）
任务 done 后后台自动跑：每秒抽 1 帧 → OCR 识别画面韩文标注 → 相同标注跨帧去重合并时间段/位置 → 复用翻译 adapter 译中文，存 `job.onscreen`。

`GET /api/jobs/{id}/onscreen`：
```json
{"id":"...","status":"done","provider":"mock","onscreen":[
 {"start":0,"end":4.8,"x":0.06,"y":0.08,"w":0.34,"h":0.07,
  "ko":"오늘의 미션","zh":"今天的任务"}]}
```
`status`: processing | done | failed；坐标为原画面 0–1 归一化。导出 `include_onscreen:true` 时中文小框按坐标烧在原标注下方（裁切画幅时位置为近似）。

⚠️ OCR 现状（不夸大）：当前机器未装 tesseract，`provider` 返回 `mock`，标注是 2 条示例数据，不是真识别。部署真 OCR 需装 `tesseract-ocr` + `tesseract-ocr-kor`（env `OCR_PROVIDER=auto` 会自动启用），或在 `app/onscreen.py` 接云 OCR。
