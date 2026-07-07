# OmniHermit — 项目全貌文档

> 本文档供 Claude Code 跨会话上下文衔接使用。任何新会话启动时应先读取此文件。

---

## 1. 项目概述

一个**本地部署的统一 AI 推理平台**，支持 LLM 对话、文生图、视频生成、TTS 语音克隆四大模态。核心约束：**同一时刻只有一个模型占用 GPU 显存**，由 `ModelScheduler` 状态机强制排他调度。

技术栈：
- **后端**: Python 3.10 + FastAPI + uvicorn + SQLAlchemy (async) + SQLite
- **前端**: React 19 + TypeScript + Vite + Tailwind CSS v4 + shadcn/ui (@radix-ui/react-xxx)
- **推理引擎**: llama-cpp-python (GGUF)、transformers (Safetensors)、diffusers (图像)、qwen-tts (语音)
- **认证**: JWT (python-jose) + bcrypt 密码哈希
- **数据库**: SQLite + aiosqlite (异步) + SQLAlchemy ORM

---

## 2. 目录结构

```
OmniHermit/
├── CLAUDE.md                    ← 本文件（项目全貌）
├── main.py                      # 启动入口（--mode api|gradio）
├── server.py                    # FastAPI 后端（端口 8087）
├── webui.py                     # Gradio WebUI（可挂载到 FastAPI /webui）
│
├── core/
│   ├── __init__.py
│   ├── scanner.py               # ModelScanner — 扫描 models/ 目录
│   ├── scheduler.py             # ModelScheduler — VRAM 状态机
│   ├── database.py              # SQLAlchemy ORM 模型 + 异步连接 + 同步读写工具
│   ├── updater.py               # update_llama_cpp() — 调用 setup_env.py
│   └── image_describer.py       # ImageDescriber — 图片转文字描述
│
├── api/
│   ├── __init__.py
│   ├── auth_history.py          # JWT 认证 + 会话历史 + 用户配置路由
│   └── models_manager.py        # 模型管理路由（本地模型列表/下载/删除）
│
├── engines/
│   ├── base_engine.py           # BaseModelEngine ABC
│   ├── llm_engine.py            # LLMEngine（GGUF + Transformers 双后端）
│   ├── image_engine.py          # ImageEngine（SD1.5 / SDXL，含 transformers 5.13 兼容补丁）
│   ├── video_engine.py          # VideoEngine（diffusers 模型无关）
│   └── tts_engine.py            # TTSEngine（Qwen3-TTS，含 transformers 5.13 兼容补丁）
│
├── models/                      # 一模一夹规范
│   ├── llm/                     # LLM 模型目录
│   ├── image/                   # 图像模型目录
│   ├── video/                   # 视频模型目录
│   └── tts/                     # TTS 模型目录
│
├── data/
│   ├── omnihermit.db            # SQLite 数据库文件
│   └── generated/               # 生成的媒体文件（持久化）
│       ├── images/              # 生成的图片 PNG
│       └── audio/               # 生成的音频 WAV
│
├── desktop_app/
│   └── frontend/                # React 前端工程
│       ├── src/
│       │   ├── App.tsx          # 根组件（Auth + Session 状态管理）
│       │   ├── main.tsx         # 入口（AuthProvider 包裹）
│       │   ├── context/
│       │   │   └── AuthContext.tsx  # 全局认证状态（JWT + localStorage）
│       │   ├── components/
│       │   │   ├── Layout.tsx       # 三栏布局 + 会话列表 + 设置弹窗
│       │   │   ├── AuthDialog.tsx   # 登录/注册弹窗
│       │   │   ├── SettingsDialog.tsx # 设置面板（通用/LLM/绘图/模型管理）
│       │   │   ├── ChatView.tsx     # LLM 聊天视图
│       │   │   ├── ImageGenView.tsx # AI 绘图视图
│       │   │   ├── VideoGenView.tsx # 视频生成视图
│       │   │   ├── TtsView.tsx      # 语音克隆视图
│       │   │   └── ui/             # shadcn/ui 组件（@radix-ui/react-xxx）
│       │   ├── hooks/
│       │   │   └── useModels.ts
│       │   ├── lib/
│       │   │   ├── api_client.ts    # API 客户端（含 JWT auth header）
│       │   │   ├── think_parser.ts
│       │   │   └── utils.ts
│       │   └── types/
│       │       └── index.ts
│       └── vite.config.ts
│
├── bin/sox/                     # SoX 音频处理二进制
├── setup_env.py                 # 环境安装脚本
└── requirements.txt
```

---

## 3. 后端架构

### 3.1 启动方式

```bash
python server.py                    # FastAPI 后端 → http://0.0.0.0:8087
python main.py                      # 默认 api 模式
python main.py --mode gradio        # 独立 Gradio
python main.py --webui              # FastAPI + Gradio 挂载在 /webui
```

启动流程：`init_db()` → `ModelScanner.scan()` → `ModelScheduler()` → 就绪

### 3.2 API 端点

**公开端点（无需认证）：**
| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/models/list` | 所有模型列表 |
| GET | `/api/models/list/{modality}` | 指定模态模型 |
| GET | `/api/status` | 系统状态 |
| GET | `/api/video/serve` | 视频文件下载 |
| GET | `/api/generated/images/{filename}` | 生成的图片文件 |
| GET | `/api/generated/audio/{filename}` | 生成的音频文件 |

**认证端点（需 JWT Bearer Token）：**
| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/auth/register` | 注册（返回 JWT） |
| POST | `/api/auth/login` | 登录（返回 JWT） |
| GET | `/api/sessions?modality=xxx` | 会话列表 |
| POST | `/api/sessions` | 新建会话 |
| GET | `/api/sessions/{id}/messages` | 会话消息 |
| DELETE | `/api/sessions/{id}` | 删除会话 |
| GET | `/api/system/config` | 用户配置 |
| POST | `/api/system/config` | 保存配置 |
| GET | `/api/models/local` | 本地模型列表 |
| POST | `/api/models/download` | 下载模型 |
| GET | `/api/models/download/progress` | 下载进度 |
| DELETE | `/api/models/delete` | 删除模型 |

**生成端点（可选 session_id 用于持久化）：**
| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/chat/completions` | LLM 聊天（SSE 流式） |
| POST | `/api/generate/image` | 文生图（返回 base64） |
| POST | `/api/generate/image/stream` | 文生图流式（SSE） |
| POST | `/api/generate/video` | 视频生成 |
| POST | `/api/generate/tts` | TTS（返回 FileResponse 分块音频流） |
| POST | `/api/upload` | 通用文件上传 |
| POST | `/api/image/describe` | 图片转文字 |
| POST | `/api/image/upload` | 图片上传 |
| POST | `/api/audio/upload` | 音频上传 |
| POST | `/api/models/refresh` | 刷新模型列表 |
| POST | `/api/engine/upgrade` | 升级 llama-cpp-python |

### 3.3 数据库设计

SQLite 数据库 `data/omnihermit.db`，使用 SQLAlchemy async ORM。

**表结构：**

```sql
-- 用户认证
CREATE TABLE users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username VARCHAR(64) UNIQUE NOT NULL,
    password_hash VARCHAR(128) NOT NULL,
    created_at DATETIME
);

-- 会话（按模态分组）
CREATE TABLE sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
    title VARCHAR(256) NOT NULL DEFAULT '新对话',
    modality VARCHAR(32) NOT NULL,  -- llm / image / video / tts
    model_name VARCHAR(128),
    created_at DATETIME
);

-- 消息
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER REFERENCES sessions(id) ON DELETE CASCADE,
    role VARCHAR(16) NOT NULL,       -- user / assistant / system
    content TEXT NOT NULL DEFAULT '',
    metadata_json TEXT,              -- JSON: 生成参数、文件路径等
    created_at DATETIME
);

-- 用户配置（KV 存储）
CREATE TABLE user_config (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
    config_key VARCHAR(64) NOT NULL,
    config_value TEXT NOT NULL DEFAULT '',
    UNIQUE(user_id, config_key)
);
```

**metadata_json 示例：**
- LLM: `{"tokens_per_second": 42.5, "completion_tokens": 128}`
- Image: `{"image_path": "/api/generated/images/img_xxx.png", "width": 512, "height": 512, "seed": 42, ...}`
- Video: `{"video_path": "/tmp/xxx.mp4", "num_frames": 49}`
- TTS: `{"audio_path": "/api/generated/audio/tts_xxx.wav", "sample_rate": 24000, ...}`

### 3.4 ModelScheduler 状态机

核心状态：`current_active_modality` + `current_active_model_path`

```
switch_modality(target_modality, target_path, engine_factory):
  1. 拦判：同模态同路径 → 跳过
  2. 卸载：old_engine.unload()
  3. 清理：gc.collect() + torch.cuda.empty_cache()
  4. 加载：engine = factory(); engine.load()
  5. 更新状态
```

### 3.5 引擎接口

```python
class BaseModelEngine(ABC):
    def load(self, device: str = "cuda") -> None: ...
    def unload(self) -> None: ...
    def generate(self, *args, **kwargs) -> Any: ...
```

**LLMEngine** 双后端：
- `.gguf` → `llama_cpp.Llama(n_gpu_layers=-1, n_ctx=4096)`，多模态模型自动提升至 `n_ctx=16384`
- 目录 → `AutoModelForCausalLM.from_pretrained(torch_dtype=bfloat16)`
- 支持文档附件（txt/docx/pdf/html）和图片多模态
- 流式输出：`Iterator[str]`
- 思考模式：`enable_thinking` 参数控制，按 `_thinking_type` 分发：
  - `"controllable"`：传递用户选择值给 Jinja2 模板渲染
  - `"forced"`：始终为 `True`，用户无法关闭
  - `"none"`：始终为 `False`，用户无法开启

**ImageEngine**：
- SD1.5 优先，架构不匹配自动回退 SDXL
- `from_single_file(torch_dtype=float16)`
- 支持参数：width、height（128-2048）、num_inference_steps（1-100）、guidance_scale（1-30）、sampler、seed
- 采样方法：default / euler_a / euler / dpm++_2m / dpm++_sde / ddim / pndm / unipc
- `generate()` → `(PIL.Image, actual_seed)`
- `generate_streaming()` → `(PIL.Image, actual_seed)` + `on_step` 回调

**VideoEngine**：
- 基于 diffusers 的 `DiffusionPipeline.from_pretrained()` 实现模型无关视频生成
- 返回 `.mp4` 文件路径

**TTSEngine**：
- Qwen3-TTS（qwen-tts 包）
- 支持 custom_voice / voice_design / base(声音克隆)
- 返回 `(sample_rate, numpy_array)`

### 3.6 transformers 5.13+ 兼容补丁

`transformers 5.13.0.dev0` 有多处 breaking changes，需要 monkey-patch：

**tts_engine.py 补丁（通用，影响所有引擎）：**
1. `check_model_inputs` — qwen_tts 用 `@check_model_inputs()` 但新版签名变了，做兼容包装
2. `PreTrainedConfig.__getattr__` — 新版对缺失 token 属性抛 AttributeError，补丁让常见 token 属性返回 None
3. `ROPE_INIT_FUNCTIONS` — 新版移除了 `'default'` key，补丁映射到 `'linear'`

**image_engine.py 补丁：**
1. `CLIPTextModel` 属性代理 — 新版 `embeddings/encoder/final_layer_norm` 移到了 `text_model` 下，加属性代理让 diffusers 的 `from_single_file` 正常工作
2. `CLIPTextModel.forward` 替换 — 旧版 causal mask 逻辑在新版失效，替换为使用 `_create_4d_causal_attention_mask`
3. `capture_outputs` stub — 修复装饰器兼容性

---

## 4. 前端架构

### 4.1 技术栈

- React 19 + TypeScript + Vite
- Tailwind CSS v4（`@tailwindcss/vite` 插件）
- shadcn/ui（**@radix-ui/react-xxx**，非 @base-ui/react）
- react-markdown + remark-gfm + rehype-highlight
- lucide-react（图标）

### 4.2 认证系统

**AuthContext** (`context/AuthContext.tsx`)：
- `user` / `token` 状态，token 持久化到 `localStorage('omnihermit_token')`
- `login()` / `register()` / `logout()` 方法
- 启动时自动恢复登录态（检查 JWT exp 字段，过期则清除）
- Token 有效期 30 天

**API 客户端** (`lib/api_client.ts`)：
- `getAuthHeaders()` 自动附加 `Authorization: Bearer <token>` 到所有请求
- `request()` 函数先解构 `headers` 再 spread `options`，避免覆盖 auth header

### 4.3 会话系统

**App.tsx 管理：**
- `currentSessionId` — 当前选中的会话 ID
- `sessions` — 当前模态的会话列表
- 模态切换时自动刷新会话列表、重置 currentSessionId

**各视图集成：**
- `currentSessionId` 变化时从 API 加载历史消息
- 发送消息时若无会话，自动 `POST /api/sessions` 创建新会话
- `prevSessionRef` 守卫：只有 session ID 真正变化时才重载，`generating` 变化不触发

### 4.4 设置面板

**SettingsDialog** (`components/SettingsDialog.tsx`)：
- **通用设置**：主题切换（浅色/深色/跟随系统）、语言、清除缓存
- **LLM 参数**：Temperature、Top P、Context Length
- **绘图/视频**：Inference Steps、CFG Scale、分辨率、采样方法
- **模型管理**：本地模型列表（带删除）、HuggingFace 下载（进度条）
- 自动防抖保存（300ms），修改时实时生效

### 4.5 shadcn/ui 组件

已安装：button, select, slider, input, scroll-area, avatar, separator, collapsible, dialog

路径别名：`@/*` → `./src/*`

### 4.6 设计体系 — Liquid Crystal

- 背景渐变：`linear-gradient(145deg, #f0f2f5, #e8ecf1, #f5f0f2)`
- 玻璃面板：`bg-white/[0.35] backdrop-blur-2xl`（侧边栏）、`bg-white/[0.25] backdrop-blur-xl`（顶栏）
- 支持暗色模式（`:root.dark` 变量覆盖）
- 优先使用内联样式确保样式生效

---

## 5. 关键依赖版本

| 包 | 版本 | 用途 |
|---|---|---|
| fastapi | 最新 | REST API 框架 |
| uvicorn | 最新 | ASGI 服务器 |
| sqlalchemy | 2.0+ | ORM（async） |
| aiosqlite | 0.20+ | SQLite 异步驱动 |
| python-jose[cryptography] | 3.3+ | JWT 编解码 |
| bcrypt | 4.0+ | 密码哈希 |
| llama-cpp-python | 0.3.23 (cu124) | GGUF 推理 |
| transformers | main/dev (5.13.0.dev0+) | Transformers 推理（需兼容补丁） |
| diffusers | 0.38.0 | 图像生成 |
| huggingface_hub | 1.19.0 | 模型下载 |
| qwen-tts | 0.1.1 | Qwen3-TTS（需兼容补丁） |
| torch | 2.x | 深度学习框架 |
| react | 19.2.6 | 前端框架 |
| @radix-ui/react-* | latest | shadcn/ui 基础组件 |
| tailwindcss | 4.3.0 | CSS 框架 |

---

## 6. 已知问题与注意事项

1. **transformers 5.13 兼容性**：qwen_tts 0.1.1 要求 transformers==4.57.3，但项目使用 5.13.0.dev0。通过 monkey-patch 解决（check_model_inputs、PreTrainedConfig、ROPE_INIT_FUNCTIONS、CLIPTextModel 属性代理）
2. **JWT sub 必须是字符串**：python-jose 要求 `sub` claim 是 string，创建 token 时用 `str(user.id)`，解码时用 `int(raw_sub)` + `options={"verify_sub": False}` 兼容新旧 token
3. **会话重载竞态**：`useEffect([currentSessionId, generating])` 中 `generating` 变化会触发历史重载，覆盖刚生成的内容。用 `prevSessionRef` 守卫解决
4. **TTS WAV 返回**：使用 `BytesIO` + `Response` 直接返回内存数据，避免 Windows FileResponse 传输截断
5. **媒体持久化**：生成的图片/音频保存到 `data/generated/` 目录，数据库存路径，前端通过 `/api/generated/` 端点加载
6. **Vite 代理**：开发模式下 `/api` 代理到 `http://127.0.0.1:8087`，SSE 流式请求需设置 `X-Accel-Buffering: no`

---

## 7. 开发规范

- **一模一夹**：每个模型必须放在 `models/{modality}/模型名/` 子目录下
- **显存排他**：同一时刻只有一个引擎占用 VRAM
- **流式优先**：LLM 推理必须用 `Iterator[str]` 流式输出
- **类型安全**：TypeScript strict + Python type hints
- **组件复用**：UI 组件使用 shadcn/ui（@radix-ui/react-xxx），不手写基础组件
- **JWT 认证**：所有写操作需要 Bearer Token，GET /api/models/list 等公开端点例外
- **媒体持久化**：生成的图片/音频必须保存到 `data/generated/` 持久目录，数据库存路径

---

## 8. 下一步开发方向

- [x] Image 标签页接入 ImageEngine
- [x] TTS 标签页接入 TTSEngine
- [x] 用户认证（JWT + bcrypt）
- [x] 会话持久化（SQLite + SQLAlchemy）
- [x] 文件上传预览（图片+文档）
- [x] 图片理解（ImageDescriber）
- [x] 设置面板（通用/LLM/绘图/模型管理）
- [x] 模型管理（本地列表/下载/删除）
- [x] 媒体持久化（图片/音频存盘 + HTTP 服务）
- [ ] Video 标签页接入 VideoEngine（后端已就绪）
- [ ] 暗色模式支持
- [ ] 模型热切换动画
