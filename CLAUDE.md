# OmniHermit — 核心架构不变量与开发红线

> 本文档仅保留**无法仅靠读代码快速推知的系统不变量与避坑约束**（2026-12-31 经消融测试精简，移除了易漂移的完整目录树与接口清单）。

## 1. 硬性架构不变量

- **单卡 GPU 显存排他调度**：同一时刻仅允许一个推理引擎占用 VRAM。所有 LLM / Image / Video / TTS 及新增推理端点**必须**经由 `core/scheduler.py`（`ModelScheduler`）申请与切换模型并显式释放旧显存，严禁在路由层或全局变量中直接常驻加载模型。
- **`transformers 5.13+` 兼容补丁**：项目运行在 `transformers 5.13.0.dev0+`，而 `qwen-tts 0.1.1` 声明依赖旧版本。新增或修改基于 `transformers` / `diffusers` / `qwen-tts` 的引擎时，必须复用 `engines/image_engine.py` 与 `engines/tts_engine.py` 中的 monkey-patch（`check_model_inputs`、`PreTrainedConfig`、`ROPE_INIT_FUNCTIONS`、`CLIPTextModel` 属性代理），**禁止通过降级 `transformers` 解决报错**。
- **JWT 鉴权与密钥边界**：
  - 签名密钥统一通过 `core/jwt_secret.py` 的 `load_jwt_secret()` 加载（优先读环境变量 `OMNIHERMIT_JWT_SECRET`，否则自动生成并持久化到 `data/.jwt_secret`，最小 32 字节），**严禁硬编码密钥**。
  - `python-jose` 要求 `sub` 为字符串：签发 token 用 `str(user.id)`；解码兼容旧 int token 时用 `int(raw_sub)` 并传 `options={"verify_sub": False}`。
  - 所有写操作端点须校验 Bearer Token；公开只读端点（如 `GET /api/models/list`、`/api/status`、`/api/generated/*`）除外。
- **一模一夹与媒体持久化**：本地模型统一存放于 `models/{llm|image|video|tts}/{模型名}/`；生成的图片/音频持久化至 `data/generated/{images|audio}/`，数据库仅保存相对路径。

## 2. 已验证的工程避坑点

- **TTS WAV 响应防截断**：Windows 下使用 `BytesIO` + FastAPI `Response` 直接返回音频字节，避免 `FileResponse` 传输截断。
- **前端会话重载竞态**：`useEffect([currentSessionId, generating])` 中 `generating` 变化可能触发历史重载覆盖刚生成的消息，需保持 `prevSessionRef` 守卫。
- **流式传输与代理**：LLM 推理统一以 `Iterator[str]` 流式产出；开发模式 Vite 将 `/api` 代理至 `http://127.0.0.1:8087`，SSE 响应需带 `X-Accel-Buffering: no`。
- **UI 组件规范**：前端使用 React 19 + TypeScript strict + Tailwind v4 + shadcn/ui（`@radix-ui/react-*`），基础交互组件优先复用 `desktop_app/frontend/src/components/ui/`，避免重复造轮子。

## 3. 本地启动速查

```bash
python server.py            # FastAPI 后端 (http://0.0.0.0:8087)
python main.py --webui      # FastAPI + Gradio (/webui)
```
