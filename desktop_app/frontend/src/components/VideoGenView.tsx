/**
 * VideoGenView — 视频生成界面（对话模式）
 *
 * 布局参考 ChatView：
 * - EmptyState：居中问候 + 浮动输入框
 * - ChatState：对话流（用户气泡 + AI 视频回复）+ 沉底输入框
 *
 * 每次生成 = 一条对话：
 *   右侧：用户提示词气泡
 *   左侧：AI 视频回复（无气泡，纯视频 + 元信息）
 */

import {
  memo, useCallback, useEffect, useRef, useState,
  type KeyboardEvent, type ChangeEvent,
} from 'react';
import {
  ArrowUp, Loader2, Settings2, Download, Check,
  Film, ImageIcon, X,
} from 'lucide-react';

import { api } from '@/lib/api_client';

// ------------------------------------------------------------------
// Types
// ------------------------------------------------------------------

interface GeneratedVideo {
  id: string;
  videoUrl: string;
  prompt: string;
  imagePath?: string;
  timestamp: number;
  params: VideoParams;
}

interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  imagePath?: string;
  video?: GeneratedVideo;
  generating?: boolean;
}

interface VideoParams {
  numFrames: number;
  numInferenceSteps: number;
  guidanceScale: number;
  fps: number;
}

interface RefImage {
  file: File;
  serverPath?: string;
  previewUrl: string;
  uploading: boolean;
  error?: string;
}

type VideoMode = 't2v' | 'i2v';

// ------------------------------------------------------------------
// 常量
// ------------------------------------------------------------------

const DEFAULT_PARAMS: VideoParams = {
  numFrames: 28,
  numInferenceSteps: 30,
  guidanceScale: 6.0,
  fps: 8,
};

let _id = 0;
const uid = () => `vid${++_id}`;
const msgId = () => `msg${++_id}`;

// ------------------------------------------------------------------
// CustomSlider — 纯 CSS 滑轨
// ------------------------------------------------------------------

function CustomSlider({
  value, onChange, min, max, step = 1,
}: {
  value: number;
  onChange: (v: number) => void;
  min: number;
  max: number;
  step?: number;
}) {
  const trackRef = useRef<HTMLDivElement>(null);
  const [dragging, setDragging] = useState(false);

  const pct = ((value - min) / (max - min)) * 100;

  const commitValue = useCallback((clientX: number) => {
    const track = trackRef.current;
    if (!track) return;
    const rect = track.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const raw = min + ratio * (max - min);
    const snapped = Math.round(raw / step) * step;
    const clamped = Math.max(min, Math.min(max, snapped));
    const rounded = step < 1 ? Math.round(clamped * 10) / 10 : Math.round(clamped);
    onChange(rounded);
  }, [min, max, step, onChange]);

  const handleMouseDown = useCallback((e: React.MouseEvent) => {
    if (e.button !== 0) return;
    e.preventDefault();
    commitValue(e.clientX);
    setDragging(true);
  }, [commitValue]);

  useEffect(() => {
    if (!dragging) return;
    const onMove = (e: MouseEvent) => { e.preventDefault(); commitValue(e.clientX); };
    const onUp = () => setDragging(false);
    document.addEventListener('mousemove', onMove);
    document.addEventListener('mouseup', onUp);
    return () => {
      document.removeEventListener('mousemove', onMove);
      document.removeEventListener('mouseup', onUp);
    };
  }, [dragging, commitValue]);

  return (
    <div
      ref={trackRef}
      onMouseDown={handleMouseDown}
      style={{
        position: 'relative', width: '100%', height: '28px',
        display: 'flex', alignItems: 'center', cursor: 'pointer', userSelect: 'none',
      }}
    >
      <div style={{ position: 'absolute', left: 0, right: 0, height: '4px', borderRadius: '2px', background: 'rgba(148,163,184,0.15)' }} />
      <div style={{ position: 'absolute', left: 0, width: `${pct}%`, height: '4px', borderRadius: '2px', background: dragging ? '#334155' : '#64748b', transition: dragging ? 'none' : 'background 0.15s' }} />
      <div style={{ position: 'absolute', left: `${pct}%`, transform: 'translateX(-50%)', width: dragging ? '18px' : '14px', height: dragging ? '18px' : '14px', borderRadius: '50%', background: '#fff', border: `2px solid ${dragging ? '#334155' : '#94a3b8'}`, boxShadow: '0 1px 4px rgba(0,0,0,0.1)', transition: dragging ? 'none' : 'width 0.15s, height 0.15s, border-color 0.15s', zIndex: 2 }} />
    </div>
  );
}

// ------------------------------------------------------------------
// SettingsPanel — 视频参数配置面板
// ------------------------------------------------------------------

function SettingsPanel({
  params, onParamsChange, onClose,
}: {
  params: VideoParams;
  onParamsChange: (p: VideoParams) => void;
  onClose: () => void;
}) {
  const panelRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const handler = (e: MouseEvent) => {
      if (panelRef.current && !panelRef.current.contains(e.target as Node)) onClose();
    };
    document.addEventListener('mousedown', handler, true);
    return () => document.removeEventListener('mousedown', handler, true);
  }, [onClose]);

  const update = (partial: Partial<VideoParams>) => onParamsChange({ ...params, ...partial });

  return (
    <div
      ref={panelRef}
      className="animate-fade-in-up"
      style={{
        position: 'absolute', bottom: 'calc(100% + 12px)', left: 0, width: '320px',
        background: 'rgba(255,255,255,0.88)', backdropFilter: 'blur(24px)',
        borderRadius: '20px', border: '1px solid rgba(255,255,255,0.6)',
        boxShadow: '0 12px 48px rgba(0,0,0,0.1), 0 4px 16px rgba(0,0,0,0.04)',
        padding: '20px', zIndex: 50,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '18px' }}>
        <span style={{ fontSize: '14px', fontWeight: 600, color: '#334155' }}>生成参数</span>
        <button onClick={onClose} style={{ width: '24px', height: '24px', borderRadius: '8px', display: 'flex', alignItems: 'center', justifyContent: 'center', border: 'none', cursor: 'pointer', background: 'transparent', color: '#94a3b8', fontSize: '16px', lineHeight: 1, transition: 'all 0.15s' }} onMouseEnter={(e) => { e.currentTarget.style.background = 'rgba(148,163,184,0.12)'; }} onMouseLeave={(e) => { e.currentTarget.style.background = 'transparent'; }}>×</button>
      </div>

      <div style={{ marginBottom: '18px' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '6px' }}>
          <label style={{ fontSize: '12px', fontWeight: 500, color: '#64748b' }}>视频帧数</label>
          <span style={{ fontSize: '12px', fontWeight: 600, color: '#334155' }}>{params.numFrames}</span>
        </div>
        <CustomSlider value={params.numFrames} onChange={(v) => update({ numFrames: v })} min={14} max={81} step={7} />
        <div style={{ fontSize: '11px', color: '#94a3b8', marginTop: '2px' }}>约 {Math.round(params.numFrames / params.fps * 10) / 10} 秒</div>
      </div>

      <div style={{ marginBottom: '18px' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '6px' }}>
          <label style={{ fontSize: '12px', fontWeight: 500, color: '#64748b' }}>采样步数</label>
          <span style={{ fontSize: '12px', fontWeight: 600, color: '#334155' }}>{params.numInferenceSteps}</span>
        </div>
        <CustomSlider value={params.numInferenceSteps} onChange={(v) => update({ numInferenceSteps: v })} min={10} max={60} step={1} />
      </div>

      <div style={{ marginBottom: '18px' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '6px' }}>
          <label style={{ fontSize: '12px', fontWeight: 500, color: '#64748b' }}>CFG 引导强度</label>
          <span style={{ fontSize: '12px', fontWeight: 600, color: '#334155' }}>{params.guidanceScale}</span>
        </div>
        <CustomSlider value={params.guidanceScale} onChange={(v) => update({ guidanceScale: v })} min={1} max={15} step={0.5} />
      </div>

      <div>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '6px' }}>
          <label style={{ fontSize: '12px', fontWeight: 500, color: '#64748b' }}>帧率 (FPS)</label>
          <span style={{ fontSize: '12px', fontWeight: 600, color: '#334155' }}>{params.fps}</span>
        </div>
        <CustomSlider value={params.fps} onChange={(v) => update({ fps: v })} min={4} max={24} step={1} />
      </div>
    </div>
  );
}

// ------------------------------------------------------------------
// RefImageChip — I2V 参考图片
// ------------------------------------------------------------------

function RefImageChip({
  refImage, onUpload, onRemove,
}: {
  refImage: RefImage | null;
  onUpload: (file: File) => void;
  onRemove: () => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);

  if (refImage) {
    return (
      <div style={{ display: 'flex', alignItems: 'center', gap: '6px', padding: '4px 8px 4px 4px', borderRadius: '12px', background: 'rgba(148,163,184,0.08)', border: '1px solid rgba(148,163,184,0.12)', maxWidth: '200px' }}>
        <div style={{ width: '28px', height: '28px', borderRadius: '8px', overflow: 'hidden', flexShrink: 0, background: 'rgba(148,163,184,0.1)' }}>
          <img src={refImage.previewUrl} alt="参考图" style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }} />
        </div>
        <span style={{ fontSize: '12px', color: '#475569', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', flex: 1 }}>
          {refImage.uploading ? '上传中…' : refImage.file.name}
        </span>
        {refImage.uploading && <Loader2 size={12} className="animate-spin" style={{ color: '#94a3b8', flexShrink: 0 }} />}
        {refImage.error && <span style={{ fontSize: '11px', color: '#ef4444', flexShrink: 0 }}>失败</span>}
        <button onClick={onRemove} style={{ flexShrink: 0, width: '18px', height: '18px', borderRadius: '50%', display: 'flex', alignItems: 'center', justifyContent: 'center', border: 'none', cursor: 'pointer', background: 'transparent', color: '#94a3b8', transition: 'all 0.15s' }} onMouseEnter={(e) => { e.currentTarget.style.color = '#475569'; }} onMouseLeave={(e) => { e.currentTarget.style.color = '#94a3b8'; }}>
          <X size={11} />
        </button>
      </div>
    );
  }

  return (
    <>
      <input ref={inputRef} type="file" accept=".png,.jpg,.jpeg,.bmp,.webp,.gif" style={{ display: 'none' }} onChange={(e) => { const file = e.target.files?.[0]; if (file) onUpload(file); e.target.value = ''; }} />
      <button onClick={() => inputRef.current?.click()} style={{ display: 'flex', alignItems: 'center', gap: '5px', padding: '5px 10px', borderRadius: '10px', border: '1px dashed rgba(148,163,184,0.3)', cursor: 'pointer', background: 'transparent', fontSize: '12px', color: '#94a3b8', transition: 'all 0.15s' }}>
        <ImageIcon size={13} />
        参考图
      </button>
    </>
  );
}

// ------------------------------------------------------------------
// VideoInputPill — 输入框
// ------------------------------------------------------------------

function VideoInputPill({
  generating, videoMode, onVideoModeSwitch,
  refImage, onRefImageUpload, onRefImageRemove,
  params, onParamsChange, onSend, currentInput, onInputChange,
}: {
  generating: boolean;
  videoMode: VideoMode;
  onVideoModeSwitch: () => void;
  refImage: RefImage | null;
  onRefImageUpload: (file: File) => void;
  onRefImageRemove: () => void;
  params: VideoParams;
  onParamsChange: (p: VideoParams) => void;
  onSend: () => void;
  currentInput: string;
  onInputChange: (v: string) => void;
}) {
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const [focused, setFocused] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [isMultiline, setIsMultiline] = useState(false);

  useEffect(() => {
    if (!currentInput && textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      setIsMultiline(false);
    }
  }, [currentInput]);

  const checkMultiline = useCallback(() => {
    const el = textareaRef.current;
    if (el) setIsMultiline(currentInput.includes('\n') || el.scrollHeight > 40);
  }, [currentInput]);

  const handleInput = useCallback((e: ChangeEvent<HTMLTextAreaElement>) => {
    onInputChange(e.target.value);
    const el = e.target;
    el.style.height = 'auto';
    el.style.height = Math.min(el.scrollHeight, 160) + 'px';
    checkMultiline();
  }, [onInputChange, checkMultiline]);

  const handleKeyDown = useCallback((e: KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); onSend(); }
  }, [onSend]);

  const canSend = currentInput.trim() && !generating && !(refImage?.uploading);
  const isT2V = videoMode === 't2v';

  return (
    <div style={{ position: 'relative', width: '100%' }}>
      {showSettings && <SettingsPanel params={params} onParamsChange={onParamsChange} onClose={() => setShowSettings(false)} />}

      <div style={{
        width: '100%', background: 'rgba(255,255,255,0.72)', backdropFilter: 'blur(24px)', WebkitBackdropFilter: 'blur(24px)',
        border: '1px solid rgba(255,255,255,0.65)', borderRadius: '32px',
        padding: isMultiline ? '6px 12px 6px 16px' : '10px 12px 10px 16px',
        display: 'flex', flexDirection: isMultiline ? 'column' : 'row',
        alignItems: isMultiline ? 'stretch' : 'center', gap: isMultiline ? '4px' : '8px',
        transition: 'all 0.3s ease',
        boxShadow: focused ? '0 0 0 1px rgba(148,163,184,0.15), 0 8px 40px rgba(0,0,0,0.08)' : '0 2px 20px rgba(0,0,0,0.04)',
      }}>
        {!isMultiline && (
          <>
            <button type="button" onClick={() => setShowSettings((v) => !v)} style={{ flexShrink: 0, width: '32px', height: '32px', borderRadius: '50%', display: 'flex', alignItems: 'center', justifyContent: 'center', border: 'none', cursor: 'pointer', background: showSettings ? 'rgba(15,23,42,0.06)' : 'transparent', color: showSettings ? '#475569' : '#94a3b8', transition: 'all 0.15s' }} tabIndex={-1} title="生成参数">
              <Settings2 size={18} strokeWidth={2} />
            </button>
            <button type="button" onClick={onVideoModeSwitch} style={{ flexShrink: 0, height: '28px', padding: '0 10px', borderRadius: '14px', border: 'none', cursor: 'pointer', background: isT2V ? 'rgba(15,23,42,0.06)' : 'rgba(100,116,139,0.08)', fontSize: '12px', fontWeight: 500, color: '#475569', display: 'flex', alignItems: 'center', gap: '4px', transition: 'all 0.15s' }} title={isT2V ? '文生视频' : '图生视频'}>
              {isT2V ? <Film size={12} /> : <ImageIcon size={12} />}
              {isT2V ? 'T2V' : 'I2V'}
            </button>
            {!isT2V && <RefImageChip refImage={refImage} onUpload={onRefImageUpload} onRemove={onRefImageRemove} />}
            <textarea ref={textareaRef} value={currentInput} onChange={handleInput} onKeyDown={handleKeyDown} onFocus={() => setFocused(true)} onBlur={() => setFocused(false)} placeholder={isT2V ? '描述你想生成的视频…' : '描述视频中的运动和变化…'} rows={1} className="w-full bg-transparent text-[15px] text-slate-800 placeholder-slate-400/50 resize-none focus:outline-none leading-[1.6] min-h-[28px] py-1" style={{ maxHeight: 160, flex: 1 }} disabled={generating} />
            <button type="button" style={{ flexShrink: 0, width: '36px', height: '36px', borderRadius: '50%', display: 'flex', alignItems: 'center', justifyContent: 'center', border: 'none', cursor: canSend || generating ? 'pointer' : 'not-allowed', background: generating ? 'transparent' : canSend ? '#0f172a' : 'transparent', color: generating ? '#f87171' : canSend ? '#ffffff' : '#cbd5e1', transition: 'all 0.2s ease', boxShadow: canSend && !generating ? '0 2px 8px rgba(15,23,42,0.2)' : 'none' }} disabled={!canSend && !generating} onClick={onSend}>
              {generating ? <Loader2 size={16} className="animate-spin" /> : <ArrowUp size={16} strokeWidth={2.5} />}
            </button>
          </>
        )}

        {isMultiline && (
          <>
            {!isT2V && <div style={{ marginBottom: '4px' }}><RefImageChip refImage={refImage} onUpload={onRefImageUpload} onRemove={onRefImageRemove} /></div>}
            <textarea ref={textareaRef} value={currentInput} onChange={handleInput} onKeyDown={handleKeyDown} onFocus={() => setFocused(true)} onBlur={() => setFocused(false)} placeholder={isT2V ? '描述你想生成的视频…' : '描述视频中的运动和变化…'} rows={1} className="w-full bg-transparent text-[15px] text-slate-800 placeholder-slate-400/50 resize-none focus:outline-none leading-[1.6] min-h-[28px] py-1" style={{ maxHeight: 160 }} disabled={generating} />
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginTop: '4px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <button type="button" onClick={() => setShowSettings((v) => !v)} style={{ flexShrink: 0, width: '32px', height: '32px', borderRadius: '50%', display: 'flex', alignItems: 'center', justifyContent: 'center', border: 'none', cursor: 'pointer', background: showSettings ? 'rgba(15,23,42,0.06)' : 'transparent', color: showSettings ? '#475569' : '#94a3b8', transition: 'all 0.15s' }} tabIndex={-1} title="生成参数">
                  <Settings2 size={18} strokeWidth={2} />
                </button>
                <button type="button" onClick={onVideoModeSwitch} style={{ flexShrink: 0, height: '28px', padding: '0 10px', borderRadius: '14px', border: 'none', cursor: 'pointer', background: isT2V ? 'rgba(15,23,42,0.06)' : 'rgba(100,116,139,0.08)', fontSize: '12px', fontWeight: 500, color: '#475569', display: 'flex', alignItems: 'center', gap: '4px', transition: 'all 0.15s' }}>
                  {isT2V ? <Film size={12} /> : <ImageIcon size={12} />}
                  {isT2V ? 'T2V' : 'I2V'}
                </button>
              </div>
              <button type="button" style={{ flexShrink: 0, width: '36px', height: '36px', borderRadius: '50%', display: 'flex', alignItems: 'center', justifyContent: 'center', border: 'none', cursor: canSend || generating ? 'pointer' : 'not-allowed', background: generating ? 'transparent' : canSend ? '#0f172a' : 'transparent', color: generating ? '#f87171' : canSend ? '#ffffff' : '#cbd5e1', transition: 'all 0.2s ease', boxShadow: canSend && !generating ? '0 2px 8px rgba(15,23,42,0.2)' : 'none' }} disabled={!canSend && !generating} onClick={onSend}>
                {generating ? <Loader2 size={16} className="animate-spin" /> : <ArrowUp size={16} strokeWidth={2.5} />}
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------
// UserBubble — 用户提示词气泡（右侧）
// ------------------------------------------------------------------

const UserBubble = memo(function UserBubble({ content, imagePath }: { content: string; imagePath?: string }) {
  return (
    <div className="animate-fade-in-up" style={{ display: 'flex', justifyContent: 'flex-end', marginBottom: '24px' }}>
      <div style={{ maxWidth: '80%' }}>
        {imagePath && (
          <div style={{ marginBottom: '6px', textAlign: 'right' }}>
            <img src={imagePath} alt="参考图" style={{ maxWidth: '200px', borderRadius: '12px', border: '1px solid rgba(148,163,184,0.15)' }} />
          </div>
        )}
        <div style={{
          background: '#e2e8f0', padding: '10px 20px', borderRadius: '9999px',
          fontSize: '15px', color: '#1e293b', lineHeight: 1.7, textAlign: 'left',
          display: 'inline-block', wordBreak: 'break-word',
        }}>
          {content}
        </div>
      </div>
    </div>
  );
});

// ------------------------------------------------------------------
// VideoReply — AI 视频回复（左侧，无气泡）
// ------------------------------------------------------------------

const VideoReply = memo(function VideoReply({ video }: { video: GeneratedVideo }) {
  const [downloaded, setDownloaded] = useState(false);

  const handleDownload = useCallback(() => {
    const a = document.createElement('a');
    a.href = video.videoUrl;
    a.download = `omnihermit_${video.id}.mp4`;
    a.click();
    setDownloaded(true);
    setTimeout(() => setDownloaded(false), 1500);
  }, [video]);

  const durationSec = Math.round(video.params.numFrames / video.params.fps * 10) / 10;

  return (
    <div className="animate-fade-in-up" style={{ marginBottom: '24px', maxWidth: '480px' }}>
      {/* 视频播放器 */}
      <div style={{
        borderRadius: '16px', overflow: 'hidden',
        border: '1px solid rgba(148,163,184,0.1)',
        boxShadow: '0 4px 24px rgba(0,0,0,0.06)',
      }}>
        <video
          src={video.videoUrl}
          controls loop muted playsInline
          style={{ width: '100%', display: 'block', aspectRatio: '16 / 9', objectFit: 'cover', background: '#000' }}
        />
      </div>

      {/* 元信息 + 下载 */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginTop: '8px', padding: '0 4px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <span style={{ fontSize: '11px', color: '#94a3b8' }}>{durationSec}秒</span>
          <span style={{ fontSize: '11px', color: '#cbd5e1' }}>·</span>
          <span style={{ fontSize: '11px', color: '#94a3b8' }}>{video.params.fps}fps</span>
          <span style={{ fontSize: '11px', color: '#cbd5e1' }}>·</span>
          <span style={{ fontSize: '11px', color: '#94a3b8' }}>{video.params.numFrames}帧</span>
          {video.params.numInferenceSteps && (
            <>
              <span style={{ fontSize: '11px', color: '#cbd5e1' }}>·</span>
              <span style={{ fontSize: '11px', color: '#94a3b8' }}>{video.params.numInferenceSteps}步</span>
            </>
          )}
          {video.imagePath && (
            <>
              <span style={{ fontSize: '11px', color: '#cbd5e1' }}>·</span>
              <span style={{ fontSize: '11px', color: '#64748b', padding: '1px 6px', borderRadius: '4px', background: 'rgba(148,163,184,0.08)' }}>I2V</span>
            </>
          )}
        </div>
        <button onClick={handleDownload} style={{ width: '28px', height: '28px', borderRadius: '8px', display: 'flex', alignItems: 'center', justifyContent: 'center', border: 'none', cursor: 'pointer', background: 'transparent', color: '#64748b', transition: 'all 0.15s' }} onMouseEnter={(e) => { e.currentTarget.style.background = 'rgba(148,163,184,0.12)'; }} onMouseLeave={(e) => { e.currentTarget.style.background = 'transparent'; }} title="下载">
          {downloaded ? <Check size={14} /> : <Download size={14} />}
        </button>
      </div>
    </div>
  );
});

// ------------------------------------------------------------------
// GeneratingBubble — 生成中状态（左侧）
// ------------------------------------------------------------------

function GeneratingBubble() {
  return (
    <div className="animate-fade-in" style={{ marginBottom: '24px', display: 'flex', alignItems: 'center', gap: '12px' }}>
      <div style={{
        width: '40px', height: '40px', borderRadius: '12px', background: 'rgba(15,23,42,0.04)',
        display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0,
      }}>
        <Loader2 size={18} className="animate-spin" style={{ color: '#64748b' }} />
      </div>
      <div>
        <div style={{ fontSize: '14px', fontWeight: 500, color: '#334155' }}>正在生成视频…</div>
        <div style={{ fontSize: '12px', color: '#94a3b8', marginTop: '2px' }}>请耐心等待，通常需要 1-3 分钟</div>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------
// EmptyState — 居中问候
// ------------------------------------------------------------------

function EmptyState({
  generating, videoMode, onVideoModeSwitch,
  refImage, onRefImageUpload, onRefImageRemove,
  params, onParamsChange, onSend, currentInput, onInputChange,
}: {
  generating: boolean;
  videoMode: VideoMode;
  onVideoModeSwitch: () => void;
  refImage: RefImage | null;
  onRefImageUpload: (file: File) => void;
  onRefImageRemove: () => void;
  params: VideoParams;
  onParamsChange: (p: VideoParams) => void;
  onSend: () => void;
  currentInput: string;
  onInputChange: (v: string) => void;
}) {
  return (
    <div style={{ flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }} className="animate-fade-in">
      {generating ? (
        <GeneratingBubble />
      ) : (
        <div style={{ textAlign: 'center', marginBottom: '48px' }} className="animate-fade-in-up stagger-1">
          <h1 style={{ fontSize: '32px', fontWeight: 600, color: '#334155', letterSpacing: '-0.02em', lineHeight: 1.2 }}>
            用文字，创造视频
          </h1>
          <p style={{ fontSize: '15px', color: '#94a3b8', marginTop: '8px' }}>
            输入描述，AI 为你生成精彩视频
          </p>
        </div>
      )}
      <div style={{ width: '100%', padding: '0 24px', display: 'flex', flexDirection: 'column', alignItems: 'center' }} className="animate-fade-in-up stagger-2">
        <div style={{ width: '100%', maxWidth: '680px' }}>
          <VideoInputPill generating={generating} videoMode={videoMode} onVideoModeSwitch={onVideoModeSwitch} refImage={refImage} onRefImageUpload={onRefImageUpload} onRefImageRemove={onRefImageRemove} params={params} onParamsChange={onParamsChange} onSend={onSend} currentInput={currentInput} onInputChange={onInputChange} />
        </div>
        {!generating && (
          <div style={{ marginTop: '12px', fontSize: '12px', color: '#94a3b8', textAlign: 'center' }}>
            支持文生视频与图生视频模式 · 点击左侧按钮调整生成参数
          </div>
        )}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------
// ChatState — 对话流 + 沉底输入框
// ------------------------------------------------------------------

function ChatState({
  messages, generating, videoMode, onVideoModeSwitch,
  refImage, onRefImageUpload, onRefImageRemove,
  params, onParamsChange, onSend, currentInput, onInputChange,
  scrollRef,
}: {
  messages: ChatMessage[];
  generating: boolean;
  videoMode: VideoMode;
  onVideoModeSwitch: () => void;
  refImage: RefImage | null;
  onRefImageUpload: (file: File) => void;
  onRefImageRemove: () => void;
  params: VideoParams;
  onParamsChange: (p: VideoParams) => void;
  onSend: () => void;
  currentInput: string;
  onInputChange: (v: string) => void;
  scrollRef: React.RefObject<HTMLDivElement | null>;
}) {
  return (
    <div className="flex-1 flex flex-col min-h-0">
      <div ref={scrollRef} className="flex-1 overflow-y-auto">
        <div className="w-full flex justify-center">
          <div style={{ width: '100%', maxWidth: '720px', padding: '40px 24px 32px', display: 'flex', flexDirection: 'column' }}>
            {messages.map((msg) => (
              <div key={msg.id}>
                {msg.role === 'user' && <UserBubble content={msg.content} imagePath={msg.imagePath} />}
                {msg.role === 'assistant' && msg.video && <VideoReply video={msg.video} />}
                {msg.role === 'assistant' && msg.generating && <GeneratingBubble />}
              </div>
            ))}
          </div>
        </div>
      </div>
      <div style={{ width: '100%', flexShrink: 0, padding: '8px 24px 20px', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
        <div style={{ width: '100%', maxWidth: '680px' }}>
          <VideoInputPill generating={generating} videoMode={videoMode} onVideoModeSwitch={onVideoModeSwitch} refImage={refImage} onRefImageUpload={onRefImageUpload} onRefImageRemove={onRefImageRemove} params={params} onParamsChange={onParamsChange} onSend={onSend} currentInput={currentInput} onInputChange={onInputChange} />
        </div>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------
// VideoGenView — 主组件
// ------------------------------------------------------------------

export function VideoGenView({
  model,
  currentSessionId, onSessionCreated,
}: {
  model: string;
  currentSessionId: number | null;
  onSessionCreated: (id: number) => void;
}) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [generating, setGenerating] = useState(false);
  const [params, setParams] = useState<VideoParams>(DEFAULT_PARAMS);
  const [videoMode, setVideoMode] = useState<VideoMode>('t2v');
  const [refImage, setRefImage] = useState<RefImage | null>(null);
  const [currentInput, setCurrentInput] = useState('');
  const scrollRef = useRef<HTMLDivElement>(null);

  // 会话 ID ref
  const sessionIdRef = useRef<number | null>(currentSessionId);
  sessionIdRef.current = currentSessionId;

  // 当 currentSessionId 真正变化时（非 generating 触发），加载历史消息
  const prevSessionRef = useRef<number | null>(currentSessionId);
  useEffect(() => {
    if (currentSessionId === prevSessionRef.current && messages.length > 0) return;
    prevSessionRef.current = currentSessionId;

    if (!currentSessionId || generating) {
      if (!currentSessionId) setMessages([]);
      return;
    }
    let cancelled = false;
    api.getSessionMessages(currentSessionId).then((data) => {
      if (cancelled) return;
      const restored: ChatMessage[] = data.messages.map((m) => ({
        id: uid(),
        role: m.role as 'user' | 'assistant',
        content: m.content,
      }));
      setMessages(restored);
    }).catch(() => {});
    return () => { cancelled = true; };
  }, [currentSessionId, generating]);

  // 自动滚动到底部
  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages.length, generating]);

  // 模式切换
  const handleVideoModeSwitch = useCallback(() => {
    setVideoMode((m) => m === 't2v' ? 'i2v' : 't2v');
    if (videoMode === 'i2v') setRefImage(null);
  }, [videoMode]);

  // 上传参考图片
  const handleRefImageUpload = useCallback(async (file: File) => {
    const previewUrl = URL.createObjectURL(file);
    setRefImage({ file, previewUrl, uploading: true });
    try {
      const result = await api.uploadImage(file);
      setRefImage((prev) => prev ? { ...prev, serverPath: result, uploading: false } : null);
    } catch (err) {
      setRefImage((prev) => prev ? { ...prev, uploading: false, error: String(err) } : null);
    }
  }, []);

  const handleRefImageRemove = useCallback(() => {
    if (refImage?.previewUrl) URL.revokeObjectURL(refImage.previewUrl);
    setRefImage(null);
  }, [refImage]);

  // 生成视频
  const handleSend = useCallback(async () => {
    const text = currentInput.trim();
    if (!text || generating || !model) return;
    if (refImage?.uploading) return;
    if (videoMode === 'i2v' && !refImage?.serverPath) return;

    // 如果没有当前会话，自动创建
    let activeSessionId = sessionIdRef.current;
    if (!activeSessionId) {
      try {
        const session = await api.createSession(text.slice(0, 50) || '视频生成', 'video', model);
        activeSessionId = session.id;
        sessionIdRef.current = session.id;
        onSessionCreated(session.id);
      } catch {
        // 创建会话失败不阻断生成
      }
    }

    const userMsgId = msgId();
    const assistantMsgId = msgId();

    // 添加用户消息 + 空的 AI 回复占位
    setMessages((prev) => [
      ...prev,
      { id: userMsgId, role: 'user', content: text, imagePath: videoMode === 'i2v' ? refImage?.previewUrl : undefined },
      { id: assistantMsgId, role: 'assistant', content: '', generating: true },
    ]);

    setCurrentInput('');
    setGenerating(true);

    try {
      const result = await api.generateVideo(
        model, text,
        videoMode === 'i2v' ? refImage?.serverPath : undefined,
        params.numFrames, params.numInferenceSteps, params.fps, params.guidanceScale,
        activeSessionId,
      );

      const blob = await api.getVideo(result.video_path);
      const videoUrl = URL.createObjectURL(blob);

      const videoItem: GeneratedVideo = {
        id: uid(), videoUrl, prompt: text,
        imagePath: videoMode === 'i2v' ? refImage?.serverPath : undefined,
        timestamp: Date.now(), params: { ...params },
      };

      // 把占位的 AI 回复替换为有视频的版本
      setMessages((prev) => prev.map((msg) =>
        msg.id === assistantMsgId ? { ...msg, generating: false, video: videoItem } : msg,
      ));
    } catch (err) {
      // 移除占位的 AI 回复，恢复用户输入
      setMessages((prev) => prev.filter((msg) => msg.id !== assistantMsgId));
      setCurrentInput(text);
      console.error('[Video] 生成失败:', err);
    } finally {
      setGenerating(false);
    }
  }, [currentInput, generating, model, videoMode, refImage, params, onSessionCreated]);

  const shared = {
    generating, videoMode, onVideoModeSwitch: handleVideoModeSwitch,
    refImage, onRefImageUpload: handleRefImageUpload, onRefImageRemove: handleRefImageRemove,
    params, onParamsChange: setParams, onSend: handleSend,
    currentInput, onInputChange: setCurrentInput,
  };

  return messages.length === 0 && !generating
    ? <EmptyState {...shared} />
    : <ChatState {...shared} messages={messages} scrollRef={scrollRef} />;
}
