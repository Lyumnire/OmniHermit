/**
 * API 客户端 — 使用相对路径，由 Vite 代理转发到后端。
 */

// ------------------------------------------------------------------
// Auth header 工具
// ------------------------------------------------------------------

function getAuthHeaders(): Record<string, string> {
  const token = localStorage.getItem('omnihermit_token');
  return token ? { Authorization: `Bearer ${token}` } : {};
}

// ------------------------------------------------------------------
// 通用请求工具
// ------------------------------------------------------------------

async function request<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const { headers: customHeaders, ...restOptions } = options;
  const res = await fetch(path, {
    ...restOptions,
    headers: { 'Content-Type': 'application/json', ...getAuthHeaders(), ...customHeaders },
  });

  if (!res.ok) {
    const body = await res.text();
    let detail = body;
    try {
      const json = JSON.parse(body);
      detail = json.detail || JSON.stringify(json);
    } catch {}
    throw new Error(`API ${res.status}: ${detail}`);
  }

  return res.json();
}

// ------------------------------------------------------------------
// 类型定义
// ------------------------------------------------------------------

/** LLM 模型条目（含思考模式元数据） */
export type ThinkingType = 'controllable' | 'forced' | 'none';

export interface LlmModelEntry {
  path: string;
  thinking_type: ThinkingType;
}

export interface ModelList {
  llm: Record<string, LlmModelEntry>;
  image: Record<string, string>;
  video: Record<string, string>;
  tts: Record<string, string>;
}

export interface ChatMessage {
  role: 'user' | 'assistant' | 'system';
  content: string;
}

/** 流式输出事件：内容块 或 元数据 */
export type StreamEvent =
  | { type: 'content'; text: string }
  | { type: 'metadata'; tokensPerSecond: number; completionTokens: number; elapsedSeconds: number };

/** 图片生成流式事件 */
export type ImageStreamEvent =
  | { type: 'progress'; step: number; total: number; preview: string | null }
  | { type: 'complete'; image: string; width: number; height: number; seed: number }
  | { type: 'error'; message: string };

// ------------------------------------------------------------------
// API 方法
// ------------------------------------------------------------------

export const api = {
  listModels: () => request<ModelList>('/api/models/list'),

  chatCompletion: async function* (
    model: string,
    messages: ChatMessage[],
    maxTokens = 2048,
    temperature = 0.7,
    imagePath?: string,
    filePath?: string,
    signal?: AbortSignal,
    enableThinking = false,
    sessionId?: number | null,
  ): AsyncGenerator<StreamEvent> {
    const res = await fetch('/api/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify({
        model,
        messages,
        max_tokens: maxTokens,
        temperature,
        stream: true,
        image_path: imagePath,
        file_path: filePath,
        enable_thinking: enableThinking,
        session_id: sessionId ?? undefined,
      }),
      signal,
    });

    if (!res.ok) throw new Error(`Chat ${res.status}: ${await res.text()}`);

    const reader = res.body!.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      // 流结束时处理残留 buffer；未结束时保留最后一段不完整行
      buffer = done ? '' : (lines.pop() || '');

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith('data: ')) continue;
        if (trimmed === 'data: [DONE]') return;
        try {
          const parsed = JSON.parse(trimmed.slice(6));
          // 元数据消息（含 usage.tokens_per_second）
          if (parsed.usage?.tokens_per_second != null) {
            yield {
              type: 'metadata',
              tokensPerSecond: parsed.usage.tokens_per_second,
              completionTokens: parsed.usage.completion_tokens ?? 0,
              elapsedSeconds: parsed.usage.elapsed_seconds ?? 0,
            };
          }
          const content = parsed.choices?.[0]?.delta?.content;
          if (content) yield { type: 'content', text: content };
        } catch (e) {
          console.warn('[SSE] JSON 解析失败:', trimmed.slice(6), e);
        }
      }

      if (done) break;
    }
    // flush decoder 剩余的多字节字符
    decoder.decode();
  },

  imageDescribe: (imagePath: string, ocr = true) =>
    request<{ description: string; metadata: Record<string, unknown> }>('/api/image/describe', {
      method: 'POST',
      body: JSON.stringify({ image_path: imagePath, ocr }),
    }),

  uploadImage: async (file: File): Promise<string> => {
    const formData = new FormData();
    formData.append('file', file);
    const res = await fetch('/api/image/upload', { method: 'POST', headers: getAuthHeaders(), body: formData });
    if (!res.ok) throw new Error(`Upload ${res.status}: ${await res.text()}`);
    const data = await res.json();
    return data.path;
  },

  uploadFile: async (file: File): Promise<{ path: string; size: number; filename: string; type: string; suffix: string }> => {
    const formData = new FormData();
    formData.append('file', file);
    const res = await fetch('/api/upload', { method: 'POST', headers: getAuthHeaders(), body: formData });
    if (!res.ok) throw new Error(`Upload ${res.status}: ${await res.text()}`);
    return res.json();
  },

  generateImage: (
    model: string,
    prompt: string,
    neg = '',
    steps = 30,
    width = 512,
    height = 512,
    guidanceScale = 7.5,
    sampler = 'default',
    seed = -1,
  ) =>
    request<{ image: string; width: number; height: number; seed: number; format: string }>('/api/generate/image', {
      method: 'POST',
      body: JSON.stringify({
        model,
        prompt,
        negative_prompt: neg,
        num_inference_steps: steps,
        width,
        height,
        guidance_scale: guidanceScale,
        sampler,
        seed,
      }),
    }),

  generateImageStream: async function* (
    model: string,
    prompt: string,
    neg = '',
    steps = 30,
    width = 512,
    height = 512,
    guidanceScale = 7.5,
    sampler = 'default',
    seed = -1,
    signal?: AbortSignal,
    sessionId?: number | null,
  ): AsyncGenerator<ImageStreamEvent> {
    const res = await fetch('/api/generate/image/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify({
        model,
        prompt,
        negative_prompt: neg,
        num_inference_steps: steps,
        width,
        height,
        guidance_scale: guidanceScale,
        sampler,
        seed,
        session_id: sessionId ?? undefined,
      }),
      signal,
    });

    if (!res.ok) throw new Error(`Image stream ${res.status}: ${await res.text()}`);

    const reader = res.body!.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = done ? '' : (lines.pop() || '');

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith('data: ')) continue;
        if (trimmed === 'data: [DONE]') return;
        try {
          const parsed = JSON.parse(trimmed.slice(6));
          if (parsed.type === 'progress' || parsed.type === 'complete' || parsed.type === 'error') {
            yield parsed as ImageStreamEvent;
          }
        } catch (e) {
          console.warn('[SSE Image] JSON 解析失败:', trimmed.slice(6), e);
        }
      }

      if (done) break;
    }
    decoder.decode();
  },

  /** TTS 语音合成：返回 Blob（WAV 音频） */
  generateTts: async (
    model: string,
    text: string,
    language = 'zh',
    speed = 1.0,
    voicePreset = 'default',
    refAudioPath?: string,
    sessionId?: number | null,
  ): Promise<Blob> => {
    const res = await fetch('/api/generate/tts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify({
        model,
        text,
        language,
        speed,
        voice_preset: voicePreset,
        ref_audio_path: refAudioPath,
        session_id: sessionId ?? undefined,
      }),
    });
    if (!res.ok) throw new Error(`TTS ${res.status}: ${await res.text()}`);
    // 后端返回 base64 JSON，解码为 Blob
    const data = await res.json();
    const b64 = data.audio;
    const binary = atob(b64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return new Blob([bytes], { type: 'audio/wav' });
  },

  /** 上传音频文件（参考音频），返回服务端路径 */
  uploadAudio: async (file: File): Promise<{ path: string; size: number; filename: string }> => {
    const formData = new FormData();
    formData.append('file', file);
    const res = await fetch('/api/audio/upload', { method: 'POST', headers: getAuthHeaders(), body: formData });
    if (!res.ok) throw new Error(`Upload ${res.status}: ${await res.text()}`);
    return res.json();
  },

  /** 视频生成：返回生成的 mp4 文件路径 */
  generateVideo: (
    model: string,
    prompt: string,
    imagePath?: string,
    numFrames = 49,
    numInferenceSteps = 50,
    fps = 8,
    guidanceScale = 6.0,
    sessionId?: number | null,
  ) =>
    request<{ video_path: string }>('/api/generate/video', {
      method: 'POST',
      body: JSON.stringify({
        model,
        prompt,
        image_path: imagePath || null,
        num_frames: numFrames,
        num_inference_steps: numInferenceSteps,
        fps,
        guidance_scale: guidanceScale,
        session_id: sessionId ?? undefined,
      }),
    }),

  /** 获取生成的视频文件：返回 Blob */
  getVideo: async (videoPath: string): Promise<Blob> => {
    const res = await fetch(`/api/video/serve?path=${encodeURIComponent(videoPath)}`, {
      headers: getAuthHeaders(),
    });
    if (!res.ok) throw new Error(`Video ${res.status}: ${await res.text()}`);
    return res.blob();
  },

  // ------------------------------------------------------------------
  // 会话管理 API
  // ------------------------------------------------------------------

  /** 获取会话列表（可按模态过滤） */
  getSessions: (modality?: string) =>
    request<Array<{ id: number; title: string; modality: string; model_name: string | null; created_at: string }>>(
      `/api/sessions${modality ? `?modality=${modality}` : ''}`,
    ),

  /** 新建会话 */
  createSession: (title: string, modality: string, modelName?: string) =>
    request<{ id: number; title: string; modality: string; model_name: string | null; created_at: string }>(
      '/api/sessions',
      {
        method: 'POST',
        body: JSON.stringify({ title, modality, model_name: modelName }),
      },
    ),

  /** 获取会话消息列表 */
  getSessionMessages: (sessionId: number) =>
    request<{
      session: { id: number; title: string; modality: string; model_name: string | null };
      messages: Array<{
        id: number;
        role: string;
        content: string;
        metadata: Record<string, unknown> | null;
        created_at: string;
      }>;
    }>(`/api/sessions/${sessionId}/messages`),

  /** 删除会话 */
  deleteSession: (sessionId: number) =>
    request<{ message: string }>(`/api/sessions/${sessionId}`, { method: 'DELETE' }),

  // ------------------------------------------------------------------
  // 用户配置 API
  // ------------------------------------------------------------------

  /** 获取用户所有配置 */
  getUserConfig: () =>
    request<{ config: Record<string, string> }>('/api/system/config'),

  /** 批量保存用户配置 */
  saveUserConfig: (configs: Record<string, string>) =>
    request<{ message: string }>('/api/system/config', {
      method: 'POST',
      body: JSON.stringify({ configs }),
    }),

  // ------------------------------------------------------------------
  // 模型管理 API
  // ------------------------------------------------------------------

  /** 获取本地已检测模型列表 */
  getLocalModels: () =>
    request<{ models: Record<string, Array<{ name: string; path: string; format: string }>> }>(
      '/api/models/local',
    ),

  /** 启动模型下载 */
  downloadModel: (repoId: string, modality: string, filename?: string) =>
    request<{ task_id: string }>('/api/models/download', {
      method: 'POST',
      body: JSON.stringify({ repo_id: repoId, modality, filename: filename || null }),
    }),

  /** 查询下载进度 */
  getDownloadProgress: () =>
    request<{ tasks: Array<{
      task_id: string;
      repo_id: string;
      filename: string | null;
      modality: string;
      status: string;
      progress: number;
      speed: number;
      total_size: number;
      downloaded: number;
      target_dir: string;
      error: string;
    }> }>('/api/models/download/progress'),

  /** 删除本地模型 */
  deleteModel: (path: string) =>
    request<{ message: string }>('/api/models/delete', {
      method: 'DELETE',
      body: JSON.stringify({ path }),
    }),
};
