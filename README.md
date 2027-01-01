# 喵喵字幕 miaomiao-subtitle

AI 视频字幕翻译与直播同传字幕：上传视频出双语字幕，直播时伴随显示中文字幕。
不只韩娱，面向多语言物料、直播与剧集。

## 结构
- `index.html` 前端（单文件）
- `app/` 后端（Python + FastAPI + ffmpeg）：上传、抽音频、转写、翻译、字幕导出
- `API.md` 接口说明

## 本地运行后端
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --port 8765
```
默认 mock 模式只验证流程。真实转写/翻译通过环境变量切换，见 `.env.example`，
真实密钥只放环境变量，绝不提交仓库。

只处理用户自己上传的文件，不抓取或托管第三方平台视频。
