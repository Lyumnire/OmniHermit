/**
 * TtsView — 语音克隆界面
 *
 * 布局：
 * - EmptyState：居中问候 + 浮动输入区（无历史时）
 * - HistoryState：音频列表 + 沉底输入区（有历史时）
 *
 * 输入区：
 * - 文本输入框（要说的话）
 * - 参考音频上传（声音克隆模型需要）
 * - 语言选择（中/英/日/韩/德/法/俄/葡/西/意/自动）
 * - 语速控制滑块
 * - 提交按钮
 */

import {
  memo, useCallback, useEffect, useRef, useState,
  type KeyboardEvent, type ChangeEvent,
} from 'react';
import {
  ArrowUp, Loader2, Music, Upload, X, Download,
  Play, Pause, ChevronRight, Settings2, Languages, Gauge,
} from 'lucide-react';

import { api } from '@/lib/api_client';

// ------------------------------------------------------------------
// Types
// ------------------------------------------------------------------

interface TtsHistoryItem {
  id: string;
  text: string;
  language: string;
  speed: number;
  audioUrl: string;       // blob URL
  refAudioName?: string;  // 参考音频文件名
  timestamp: number;
}

interface RefAudio {
  file: File;
  serverPath?: string;
  uploading: boolean;
  error?: string;
}

// ------------------------------------------------------------------
// 常量
// ------------------------------------------------------------------

const LANGUAGE_OPTIONS = [
  { value: 'zh', label: '中文' },
  { value: 'en', label: 'English' },
  { value: 'ja', label: '日本語' },
  { value: 'ko', label: '한국어' },
  { value: 'de', label: 'Deutsch' },
  { value: 'fr', label: 'Français' },
  { value: 'ru', label: 'Русский' },
  { value: 'pt', label: 'Português' },
  { value: 'es', label: 'Español' },
  { value: 'it', label: 'Italiano' },
  { value: 'auto', label: '自动检测' },
];

let _id = 0;
const uid = () => `tts${++_id}`;

// ------------------------------------------------------------------
// CustomSlider — 复用 ImageGenView 风格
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
    const rounded = step < 1 ? Math.round(clamped * 100) / 100 : Math.round(clamped);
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
        position: 'relative',
        width: '100%',
        height: '28px',
        display: 'flex',
        alignItems: 'center',
        cursor: 'pointer',
        userSelect: 'none',
      }}
    >
      <div style={{
        position: 'absolute',
        left: 0, right: 0,
        height: '4px',
        borderRadius: '2px',
        background: 'rgba(148,163,184,0.15)',
      }} />
      <div style={{
        position: 'absolute',
        left: 0,
        width: `${pct}%`,
        height: '4px',
        borderRadius: '2px',
        background: dragging ? '#334155' : '#64748b',
        transition: dragging ? 'none' : 'background 0.15s',
      }} />
      <div style={{
        position: 'absolute',
        left: `${pct}%`,
        transform: 'translateX(-50%)',
        width: dragging ? '18px' : '14px',
        height: dragging ? '18px' : '14px',
        borderRadius: '50%',
        background: '#fff',
        border: `2px solid ${dragging ? '#334155' : '#94a3b8'}`,
        boxShadow: '0 1px 4px rgba(0,0,0,0.1)',
        transition: dragging ? 'none' : 'width 0.15s, height 0.15s, border-color 0.15s',
        zIndex: 2,
      }} />
    </div>
  );
}

// ------------------------------------------------------------------
// CustomSelect — 复用 ImageGenView 风格
// ------------------------------------------------------------------

function CustomSelect({
  value, onChange, options, placeholder,
}: {
  value: string;
  onChange: (v: string) => void;
  options: { value: string; label: string }[];
  placeholder?: string;
}) {
  const [open, setOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const selected = options.find((o) => o.value === value);

  useEffect(() => {
    if (!open) return;
    const handler = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', handler, true);
    return () => document.removeEventListener('mousedown', handler, true);
  }, [open]);

  return (
    <div ref={containerRef} style={{ position: 'relative' }}>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        style={{
          width: '100%',
          height: '36px',
          padding: '0 12px',
          borderRadius: '10px',
          border: '1px solid rgba(148,163,184,0.18)',
          background: 'rgba(255,255,255,0.7)',
          fontSize: '13px',
          color: '#334155',
          cursor: 'pointer',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          transition: 'all 0.15s',
          outline: 'none',
        }}
        onMouseEnter={(e) => { e.currentTarget.style.borderColor = 'rgba(148,163,184,0.35)'; }}
        onMouseLeave={(e) => { e.currentTarget.style.borderColor = 'rgba(148,163,184,0.18)'; }}
      >
        <span>{selected?.label ?? placeholder ?? value}</span>
        <ChevronRight
          size={14}
          style={{
            color: '#94a3b8',
            transform: open ? 'rotate(90deg)' : 'rotate(0deg)',
            transition: 'transform 0.15s',
          }}
        />
      </button>
      {open && (
        <div
          className="animate-fade-in"
          style={{
            position: 'absolute',
            top: 'calc(100% + 4px)',
            left: 0, right: 0,
            background: 'rgba(255,255,255,0.92)',
            backdropFilter: 'blur(20px)',
            borderRadius: '12px',
            border: '1px solid rgba(255,255,255,0.6)',
            boxShadow: '0 8px 32px rgba(0,0,0,0.1)',
            padding: '4px',
            zIndex: 100,
            maxHeight: '240px',
            overflowY: 'auto',
          }}
        >
          {options.map((opt) => (
            <button
              key={opt.value}
              type="button"
              onClick={() => { onChange(opt.value); setOpen(false); }}
              style={{
                width: '100%',
                padding: '7px 10px',
                borderRadius: '8px',
                border: 'none',
                cursor: 'pointer',
                fontSize: '13px',
                textAlign: 'left',
                transition: 'background 0.1s',
                background: opt.value === value ? 'rgba(15,23,42,0.06)' : 'transparent',
                color: opt.value === value ? '#1e293b' : '#475569',
                fontWeight: opt.value === value ? 500 : 400,
              }}
              onMouseEnter={(e) => {
                if (opt.value !== value) e.currentTarget.style.background = 'rgba(148,163,184,0.08)';
              }}
              onMouseLeave={(e) => {
                if (opt.value !== value) e.currentTarget.style.background = 'transparent';
              }}
            >
              {opt.label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

// ------------------------------------------------------------------
// AudioCard — 单条音频记录卡片
// ------------------------------------------------------------------

const AudioCard = memo(function AudioCard({ item }: { item: TtsHistoryItem }) {
  const audioRef = useRef<HTMLAudioElement>(null);
  const progressRef = useRef(0);
  const [displayProgress, setDisplayProgress] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [duration, setDuration] = useState(0);
  const [audioError, setAudioError] = useState(false);
  const rafRef = useRef(0);

  const langLabel = LANGUAGE_OPTIONS.find(l => l.value === item.language)?.label ?? item.language;

  // requestAnimationFrame 进度更新，保证丝滑
  const tick = useCallback(() => {
    const el = audioRef.current;
    if (!el) return;
    const d = el.duration || 1;
    const p = el.ended ? 1 : Math.min(el.currentTime / d, 1);
    progressRef.current = p;
    setDisplayProgress(p);
    if (!el.ended && !el.paused) {
      rafRef.current = requestAnimationFrame(tick);
    }
  }, []);

  const togglePlay = useCallback(() => {
    const el = audioRef.current;
    if (!el) return;
    if (el.ended) {
      el.currentTime = 0;
      el.play().then(() => {
        setPlaying(true);
        rafRef.current = requestAnimationFrame(tick);
      }).catch(() => setAudioError(true));
    } else if (playing) {
      el.pause();
      setPlaying(false);
      cancelAnimationFrame(rafRef.current);
    } else {
      el.play().then(() => {
        setPlaying(true);
        rafRef.current = requestAnimationFrame(tick);
      }).catch(() => setAudioError(true));
    }
  }, [playing, tick]);

  // 卸载时清理 raf
  useEffect(() => {
    return () => cancelAnimationFrame(rafRef.current);
  }, []);

  const handleDownload = useCallback(() => {
    const a = document.createElement('a');
    a.href = item.audioUrl;
    a.download = `omnihermit_${item.id}.wav`;
    a.click();
  }, [item]);

  const formatTime = (s: number) => {
    if (!s || !isFinite(s)) return '0:00';
    const m = Math.floor(s / 60);
    const sec = Math.floor(s % 60);
    return `${m}:${sec.toString().padStart(2, '0')}`;
  };

  const seekTo = useCallback((e: React.MouseEvent) => {
    const el = audioRef.current;
    if (!el || !duration) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    el.currentTime = ratio * duration;
    progressRef.current = ratio;
    setDisplayProgress(ratio);
  }, [duration]);

  return (
    <div
      className="animate-fade-in-up"
      style={{
        borderRadius: '16px',
        border: '1px solid rgba(148,163,184,0.1)',
        background: 'rgba(255,255,255,0.5)',
        backdropFilter: 'blur(12px)',
        boxShadow: '0 4px 24px rgba(0,0,0,0.04)',
        padding: '16px 18px',
        transition: 'transform 0.2s, box-shadow 0.2s',
      }}
      onMouseEnter={(e) => {
        e.currentTarget.style.transform = 'translateY(-1px)';
        e.currentTarget.style.boxShadow = '0 8px 32px rgba(0,0,0,0.06)';
      }}
      onMouseLeave={(e) => {
        e.currentTarget.style.transform = 'translateY(0)';
        e.currentTarget.style.boxShadow = '0 4px 24px rgba(0,0,0,0.04)';
      }}
    >
      <audio
        ref={audioRef}
        src={item.audioUrl}
        preload="auto"
        onPlay={() => {
          setPlaying(true);
          rafRef.current = requestAnimationFrame(tick);
        }}
        onPause={() => {
          setPlaying(false);
          cancelAnimationFrame(rafRef.current);
        }}
        onEnded={() => {
          setPlaying(false);
          cancelAnimationFrame(rafRef.current);
          progressRef.current = 1;
          setDisplayProgress(1);
        }}
        onLoadedMetadata={() => {
          const el = audioRef.current;
          if (el) setDuration(el.duration);
        }}
        onError={() => {
          console.error('[Audio] 解码失败:', item.id, audioRef.current?.error);
          setAudioError(true);
        }}
      />

      {/* 文本内容 */}
      <div style={{
        fontSize: '14px',
        color: '#334155',
        lineHeight: 1.6,
        marginBottom: '12px',
        overflow: 'hidden',
        textOverflow: 'ellipsis',
        display: '-webkit-box',
        WebkitLineClamp: 2,
        WebkitBoxOrient: 'vertical',
      }}>
        {item.text}
      </div>

      {/* 音频播放条 */}
      <div style={{
        display: 'flex',
        alignItems: 'center',
        gap: '10px',
        marginBottom: '10px',
      }}>
        <button
          onClick={togglePlay}
          style={{
            flexShrink: 0,
            width: '32px',
            height: '32px',
            borderRadius: '50%',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            border: 'none',
            cursor: audioError ? 'not-allowed' : 'pointer',
            background: audioError ? 'rgba(239,68,68,0.08)' : playing ? '#334155' : 'rgba(15,23,42,0.06)',
            color: audioError ? '#dc2626' : playing ? '#fff' : '#475569',
            transition: 'all 0.15s',
          }}
          title={audioError ? '音频解码失败，请尝试下载' : undefined}
        >
          {audioError ? <X size={14} /> : playing ? <Pause size={14} /> : <Play size={14} style={{ marginLeft: '1px' }} />}
        </button>

        {/* 进度条 */}
        <div
          style={{
            flex: 1,
            height: '4px',
            borderRadius: '2px',
            background: 'rgba(148,163,184,0.15)',
            position: 'relative',
            cursor: 'pointer',
          }}
          onClick={seekTo}
        >
          <div style={{
            position: 'absolute',
            left: 0,
            top: 0,
            bottom: 0,
            width: `${displayProgress * 100}%`,
            borderRadius: '2px',
            background: '#64748b',
          }} />
        </div>

        {/* 时间 */}
        <span style={{ fontSize: '11px', color: '#94a3b8', fontVariantNumeric: 'tabular-nums', minWidth: '36px', textAlign: 'right' }}>
          {duration > 0 ? formatTime(duration) : '--:--'}
        </span>

        {/* 下载 */}
        <button
          onClick={handleDownload}
          style={{
            flexShrink: 0,
            width: '28px', height: '28px', borderRadius: '8px',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            border: 'none', cursor: 'pointer', background: 'transparent',
            color: '#64748b', transition: 'all 0.15s',
          }}
          onMouseEnter={(e) => { e.currentTarget.style.background = 'rgba(148,163,184,0.12)'; }}
          onMouseLeave={(e) => { e.currentTarget.style.background = 'transparent'; }}
          title="下载"
        >
          <Download size={14} />
        </button>
      </div>

      {/* 元信息标签 */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
        <span style={{
          fontSize: '11px',
          color: '#64748b',
          padding: '2px 8px',
          borderRadius: '6px',
          background: 'rgba(148,163,184,0.08)',
          display: 'flex',
          alignItems: 'center',
          gap: '3px',
        }}>
          <Languages size={10} />
          {langLabel}
        </span>
        <span style={{
          fontSize: '11px',
          color: '#64748b',
          padding: '2px 8px',
          borderRadius: '6px',
          background: 'rgba(148,163,184,0.08)',
          display: 'flex',
          alignItems: 'center',
          gap: '3px',
        }}>
          <Gauge size={10} />
          {item.speed}×
        </span>
        {item.refAudioName && (
          <span style={{
            fontSize: '11px',
            color: '#64748b',
            padding: '2px 8px',
            borderRadius: '6px',
            background: 'rgba(148,163,184,0.08)',
            display: 'flex',
            alignItems: 'center',
            gap: '3px',
          }}>
            <Music size={10} />
            {item.refAudioName}
          </span>
        )}
        <span style={{ marginLeft: 'auto', fontSize: '11px', color: '#94a3b8' }}>
          {new Date(item.timestamp).toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' })}
        </span>
      </div>
    </div>
  );
});

// ------------------------------------------------------------------
// SpeedInput — 可编辑的语速数值输入
// ------------------------------------------------------------------

function SpeedInput({ value, onChange }: { value: number; onChange: (v: number) => void }) {
  const [text, setText] = useState(value.toFixed(2));
  const [editing, setEditing] = useState(false);

  useEffect(() => {
    if (!editing) setText(value.toFixed(2));
  }, [value, editing]);

  const commit = () => {
    setEditing(false);
    const n = parseFloat(text);
    if (!isNaN(n)) {
      const clamped = Math.max(0.5, Math.min(2.0, Math.round(n * 100) / 100));
      onChange(clamped);
      setText(clamped.toFixed(2));
    } else {
      setText(value.toFixed(2));
    }
  };

  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: '2px' }}>
      <input
        type="text"
        value={text}
        onFocus={() => setEditing(true)}
        onBlur={commit}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => { if (e.key === 'Enter') (e.target as HTMLInputElement).blur(); }}
        style={{
          width: '42px',
          height: '22px',
          padding: '0 2px',
          borderRadius: '6px',
          border: '1px solid rgba(148,163,184,0.18)',
          background: editing ? 'rgba(255,255,255,0.9)' : 'transparent',
          fontSize: '12px',
          fontWeight: 600,
          color: '#334155',
          textAlign: 'center',
          outline: 'none',
          transition: 'all 0.15s',
        }}
        onFocusCapture={(e) => { e.currentTarget.style.borderColor = 'rgba(100,116,139,0.4)'; }}
        onBlurCapture={(e) => { e.currentTarget.style.borderColor = 'rgba(148,163,184,0.18)'; }}
      />
      <span style={{ fontSize: '12px', fontWeight: 600, color: '#334155' }}>×</span>
    </div>
  );
}

// ------------------------------------------------------------------
// SettingsPanel — 参数设置面板（语言 + 语速）
// ------------------------------------------------------------------

function SettingsPanel({
  language, speed,
  onLanguageChange, onSpeedChange,
  onClose,
}: {
  language: string;
  speed: number;
  onLanguageChange: (v: string) => void;
  onSpeedChange: (v: number) => void;
  onClose: () => void;
}) {
  const panelRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const handler = (e: MouseEvent) => {
      if (panelRef.current && !panelRef.current.contains(e.target as Node)) {
        onClose();
      }
    };
    document.addEventListener('mousedown', handler, true);
    return () => document.removeEventListener('mousedown', handler, true);
  }, [onClose]);

  return (
    <div
      ref={panelRef}
      className="animate-fade-in-up"
      style={{
        position: 'absolute',
        bottom: 'calc(100% + 12px)',
        left: 0,
        width: '300px',
        background: 'rgba(255,255,255,0.88)',
        backdropFilter: 'blur(24px)',
        borderRadius: '20px',
        border: '1px solid rgba(255,255,255,0.6)',
        boxShadow: '0 12px 48px rgba(0,0,0,0.1), 0 4px 16px rgba(0,0,0,0.04)',
        padding: '20px',
        zIndex: 50,
      }}
    >
      {/* 标题 */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '18px' }}>
        <span style={{ fontSize: '14px', fontWeight: 600, color: '#334155' }}>语音参数</span>
        <button
          onClick={onClose}
          style={{
            width: '24px', height: '24px', borderRadius: '8px',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            border: 'none', cursor: 'pointer', background: 'transparent',
            color: '#94a3b8', fontSize: '16px', lineHeight: 1, transition: 'all 0.15s',
          }}
          onMouseEnter={(e) => { e.currentTarget.style.background = 'rgba(148,163,184,0.12)'; }}
          onMouseLeave={(e) => { e.currentTarget.style.background = 'transparent'; }}
        >
          ×
        </button>
      </div>

      {/* 语言选择 */}
      <div style={{ marginBottom: '18px' }}>
        <label style={{ fontSize: '12px', fontWeight: 500, color: '#64748b', marginBottom: '6px', display: 'block' }}>
          语言
        </label>
        <CustomSelect
          value={language}
          onChange={onLanguageChange}
          options={LANGUAGE_OPTIONS}
        />
      </div>

      {/* 语速控制 */}
      <div>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '6px' }}>
          <label style={{ fontSize: '12px', fontWeight: 500, color: '#64748b' }}>语速</label>
          <SpeedInput value={speed} onChange={onSpeedChange} />
        </div>
        <CustomSlider value={speed} onChange={onSpeedChange} min={0.5} max={2.0} step={0.01} />
      </div>
    </div>
  );
}

// ------------------------------------------------------------------
// RefAudioChip — 参考音频上传/显示
// ------------------------------------------------------------------

function RefAudioChip({
  refAudio,
  onUpload,
  onRemove,
}: {
  refAudio: RefAudio | null;
  onUpload: (file: File) => void;
  onRemove: () => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragOver(false);
    const file = e.dataTransfer.files[0];
    if (file && /\.(wav|mp3|flac|ogg|m4a|aac)$/i.test(file.name)) {
      onUpload(file);
    }
  }, [onUpload]);

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragOver(true);
  }, []);

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragOver(false);
  }, []);

  if (refAudio) {
    return (
      <div
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: '6px',
          padding: '5px 10px',
          borderRadius: '10px',
          background: dragOver ? 'rgba(148,163,184,0.15)' : 'rgba(148,163,184,0.08)',
          border: `1px solid ${dragOver ? 'rgba(100,116,139,0.3)' : 'rgba(148,163,184,0.12)'}`,
          maxWidth: '200px',
          transition: 'all 0.15s',
        }}
      >
        <Music size={13} style={{ color: '#64748b', flexShrink: 0 }} />
        <span style={{
          fontSize: '12px',
          color: '#475569',
          overflow: 'hidden',
          textOverflow: 'ellipsis',
          whiteSpace: 'nowrap',
          flex: 1,
        }}>
          {refAudio.uploading ? '上传中…' : refAudio.file.name}
        </span>
        {refAudio.uploading && <Loader2 size={12} className="animate-spin" style={{ color: '#94a3b8', flexShrink: 0 }} />}
        {refAudio.error && <span style={{ fontSize: '11px', color: '#ef4444', flexShrink: 0 }}>失败</span>}
        <button
          onClick={onRemove}
          style={{
            flexShrink: 0,
            width: '18px', height: '18px', borderRadius: '50%',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            border: 'none', cursor: 'pointer', background: 'transparent',
            color: '#94a3b8', transition: 'all 0.15s',
          }}
          onMouseEnter={(e) => { e.currentTarget.style.color = '#475569'; }}
          onMouseLeave={(e) => { e.currentTarget.style.color = '#94a3b8'; }}
        >
          <X size={11} />
        </button>
      </div>
    );
  }

  return (
    <>
      <input
        ref={inputRef}
        type="file"
        accept=".wav,.mp3,.flac,.ogg,.m4a,.aac"
        style={{ display: 'none' }}
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onUpload(file);
          e.target.value = '';
        }}
      />
      <button
        onClick={() => inputRef.current?.click()}
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: '5px',
          padding: '5px 10px',
          borderRadius: '10px',
          border: `1px dashed ${dragOver ? 'rgba(100,116,139,0.5)' : 'rgba(148,163,184,0.3)'}`,
          cursor: 'pointer',
          background: dragOver ? 'rgba(148,163,184,0.08)' : 'transparent',
          fontSize: '12px',
          color: dragOver ? '#475569' : '#94a3b8',
          transition: 'all 0.15s',
        }}
        title="上传或拖拽参考音频用于声音克隆"
      >
        <Upload size={13} />
        参考音频
      </button>
    </>
  );
}

// ------------------------------------------------------------------
// TtsInputPill — 语音克隆输入区
// ------------------------------------------------------------------

function TtsInputPill({
  generating, language, speed, refAudio,
  onLanguageChange, onSpeedChange, onRefAudioUpload, onRefAudioRemove,
  onSend, currentInput, onInputChange,
}: {
  generating: boolean;
  language: string;
  speed: number;
  refAudio: RefAudio | null;
  onLanguageChange: (v: string) => void;
  onSpeedChange: (v: number) => void;
  onRefAudioUpload: (file: File) => void;
  onRefAudioRemove: () => void;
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
    if (el) {
      const hasNewline = currentInput.includes('\n');
      const isTooTall = el.scrollHeight > 40;
      setIsMultiline(hasNewline || isTooTall);
    }
  }, [currentInput]);

  const handleInput = useCallback((e: ChangeEvent<HTMLTextAreaElement>) => {
    onInputChange(e.target.value);
    const el = e.target;
    el.style.height = 'auto';
    el.style.height = Math.min(el.scrollHeight, 160) + 'px';
    checkMultiline();
  }, [onInputChange, checkMultiline]);

  const handleKeyDown = useCallback((e: KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      onSend();
    }
  }, [onSend]);

  const canSend = currentInput.trim() && !generating && !(refAudio?.uploading);

  return (
    <div style={{ position: 'relative', width: '100%' }}>
      {/* 设置面板 */}
      {showSettings && (
        <SettingsPanel
          language={language}
          speed={speed}
          onLanguageChange={onLanguageChange}
          onSpeedChange={onSpeedChange}
          onClose={() => setShowSettings(false)}
        />
      )}

      {/* 输入框主体 */}
      <div
        style={{
          width: '100%',
          background: 'rgba(255,255,255,0.72)',
          backdropFilter: 'blur(24px)',
          WebkitBackdropFilter: 'blur(24px)',
          border: '1px solid rgba(255,255,255,0.65)',
          borderRadius: '32px',
          padding: isMultiline ? '6px 12px 6px 16px' : '10px 12px 10px 16px',
          display: 'flex',
          flexDirection: isMultiline ? 'column' : 'row',
          alignItems: isMultiline ? 'stretch' : 'center',
          gap: isMultiline ? '4px' : '8px',
          transition: 'all 0.3s ease',
          boxShadow: focused
            ? '0 0 0 1px rgba(148,163,184,0.15), 0 8px 40px rgba(0,0,0,0.08), 0 20px 60px rgba(0,0,0,0.05)'
            : '0 2px 20px rgba(0,0,0,0.04), 0 8px 40px rgba(0,0,0,0.03)',
        }}
      >
        {/* 单行：设置按钮 + 参考音频 + 文本 + 发送 */}
        {!isMultiline && (
          <>
            <button
              type="button"
              onClick={() => setShowSettings((v) => !v)}
              style={{
                flexShrink: 0,
                width: '32px',
                height: '32px',
                borderRadius: '50%',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                border: 'none',
                cursor: 'pointer',
                background: showSettings ? 'rgba(15,23,42,0.06)' : 'transparent',
                color: showSettings ? '#475569' : '#94a3b8',
                transition: 'all 0.15s',
              }}
              tabIndex={-1}
              title="语音参数"
            >
              <Settings2 size={18} strokeWidth={2} />
            </button>

            <RefAudioChip
              refAudio={refAudio}
              onUpload={onRefAudioUpload}
              onRemove={onRefAudioRemove}
            />

            <textarea
              ref={textareaRef}
              value={currentInput}
              onChange={handleInput}
              onKeyDown={handleKeyDown}
              onFocus={() => setFocused(true)}
              onBlur={() => setFocused(false)}
              placeholder="输入要合成的文字…"
              rows={1}
              className="w-full bg-transparent text-[15px] text-slate-800 placeholder-slate-400/50 resize-none focus:outline-none leading-[1.6] min-h-[28px] py-1"
              style={{ maxHeight: 160, flex: 1 }}
              disabled={generating}
            />

            <button
              type="button"
              style={{
                flexShrink: 0,
                width: '36px',
                height: '36px',
                borderRadius: '50%',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                border: 'none',
                cursor: canSend || generating ? 'pointer' : 'not-allowed',
                background: generating ? 'transparent' : canSend ? '#0f172a' : 'transparent',
                color: generating ? '#f87171' : canSend ? '#ffffff' : '#cbd5e1',
                transition: 'all 0.2s ease',
                boxShadow: canSend && !generating ? '0 2px 8px rgba(15,23,42,0.2)' : 'none',
              }}
              disabled={!canSend && !generating}
              onClick={onSend}
            >
              {generating ? <Loader2 size={16} className="animate-spin" /> : <ArrowUp size={16} strokeWidth={2.5} />}
            </button>
          </>
        )}

        {/* 多行：文本在上，底部按钮栏 */}
        {isMultiline && (
          <>
            <textarea
              ref={textareaRef}
              value={currentInput}
              onChange={handleInput}
              onKeyDown={handleKeyDown}
              onFocus={() => setFocused(true)}
              onBlur={() => setFocused(false)}
              placeholder="输入要合成的文字…"
              rows={1}
              className="w-full bg-transparent text-[15px] text-slate-800 placeholder-slate-400/50 resize-none focus:outline-none leading-[1.6] min-h-[28px] py-1"
              style={{ maxHeight: 160 }}
              disabled={generating}
            />

            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginTop: '4px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <button
                  type="button"
                  onClick={() => setShowSettings((v) => !v)}
                  style={{
                    flexShrink: 0,
                    width: '32px',
                    height: '32px',
                    borderRadius: '50%',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    border: 'none',
                    cursor: 'pointer',
                    background: showSettings ? 'rgba(15,23,42,0.06)' : 'transparent',
                    color: showSettings ? '#475569' : '#94a3b8',
                    transition: 'all 0.15s',
                  }}
                  tabIndex={-1}
                  title="语音参数"
                >
                  <Settings2 size={18} strokeWidth={2} />
                </button>

                <RefAudioChip
                  refAudio={refAudio}
                  onUpload={onRefAudioUpload}
                  onRemove={onRefAudioRemove}
                />
              </div>

              <button
                type="button"
                style={{
                  flexShrink: 0,
                  width: '36px',
                  height: '36px',
                  borderRadius: '50%',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  border: 'none',
                  cursor: canSend || generating ? 'pointer' : 'not-allowed',
                  background: generating ? 'transparent' : canSend ? '#0f172a' : 'transparent',
                  color: generating ? '#f87171' : canSend ? '#ffffff' : '#cbd5e1',
                  transition: 'all 0.2s ease',
                  boxShadow: canSend && !generating ? '0 2px 8px rgba(15,23,42,0.2)' : 'none',
                }}
                disabled={!canSend && !generating}
                onClick={onSend}
              >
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
// ErrorBanner — 错误提示条
// ------------------------------------------------------------------

function ErrorBanner({ message }: { message: string }) {
  return (
    <div
      className="animate-fade-in"
      style={{
        marginBottom: '12px',
        padding: '10px 16px',
        borderRadius: '14px',
        background: 'rgba(239,68,68,0.08)',
        border: '1px solid rgba(239,68,68,0.15)',
        display: 'flex',
        alignItems: 'center',
        gap: '8px',
      }}
    >
      <span style={{ fontSize: '13px', color: '#dc2626', flex: 1, lineHeight: 1.4 }}>
        {message}
      </span>
    </div>
  );
}

// ------------------------------------------------------------------
// EmptyState — 居中问候
// ------------------------------------------------------------------

function EmptyState({
  generating, language, speed, refAudio, error,
  onLanguageChange, onSpeedChange, onRefAudioUpload, onRefAudioRemove,
  onSend, currentInput, onInputChange,
}: {
  generating: boolean;
  language: string;
  speed: number;
  refAudio: RefAudio | null;
  error: string | null;
  onLanguageChange: (v: string) => void;
  onSpeedChange: (v: number) => void;
  onRefAudioUpload: (file: File) => void;
  onRefAudioRemove: () => void;
  onSend: () => void;
  currentInput: string;
  onInputChange: (v: string) => void;
}) {
  return (
    <div style={{ flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }} className="animate-fade-in">
      <div style={{ textAlign: 'center', marginBottom: '48px' }} className="animate-fade-in-up stagger-1">
        <h1 style={{ fontSize: '32px', fontWeight: 600, color: '#334155', letterSpacing: '-0.02em', lineHeight: 1.2 }}>
          用文字，复刻声音
        </h1>
        <p style={{ fontSize: '15px', color: '#94a3b8', marginTop: '8px' }}>
          上传参考音频，AI 为你克隆任何声音
        </p>
      </div>
      <div style={{ width: '100%', padding: '0 24px', display: 'flex', flexDirection: 'column', alignItems: 'center' }} className="animate-fade-in-up stagger-2">
        <div style={{ width: '100%', maxWidth: '680px' }}>
          {error && <ErrorBanner message={error} />}
          <TtsInputPill
            generating={generating}
            language={language}
            speed={speed}
            refAudio={refAudio}
            onLanguageChange={onLanguageChange}
            onSpeedChange={onSpeedChange}
            onRefAudioUpload={onRefAudioUpload}
            onRefAudioRemove={onRefAudioRemove}
            onSend={onSend}
            currentInput={currentInput}
            onInputChange={onInputChange}
          />
        </div>
        <div style={{ marginTop: '12px', fontSize: '12px', color: '#94a3b8', textAlign: 'center' }}>
          支持中文、英文、日文等多种语言 · 上传参考音频可克隆声音
        </div>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------
// ------------------------------------------------------------------
// Bubble — TTS 对话气泡
// ------------------------------------------------------------------

const Bubble = memo(function Bubble({
  role, content, isPending
}: {
  role: 'user' | 'assistant';
  content?: React.ReactNode;
  isPending?: boolean;
}) {
  const isUser = role === 'user';

  if (isUser) {
    return (
      <div className="w-full flex justify-end msg-enter">
        <div
          style={{
            maxWidth: '80%',
            background: '#e2e8f0',
            color: '#1e293b',
            borderRadius: '24px',
            padding: '10px 20px',
            fontSize: '15px',
            lineHeight: '1.6',
            wordBreak: 'break-word',
            whiteSpace: 'pre-wrap',
          }}
        >
          {content}
        </div>
      </div>
    );
  }

  // Assistant Bubble
  return (
    <div className="w-full flex justify-start msg-enter">
      <div style={{ maxWidth: '80%', minWidth: '320px' }}>
        {isPending ? (
          <div
            style={{
              display: 'flex', alignItems: 'center', gap: '10px',
              padding: '16px 18px',
              background: 'rgba(255,255,255,0.5)',
              borderRadius: '16px',
              border: '1px solid rgba(148,163,184,0.1)',
              boxShadow: '0 4px 24px rgba(0,0,0,0.02)',
            }}
          >
            <Loader2 size={16} className="animate-spin" style={{ color: '#64748b' }} />
            <span style={{ fontSize: '13px', color: '#64748b' }}>正在为您合成声音...</span>
          </div>
        ) : (
          content
        )}
      </div>
    </div>
  );
});

// ------------------------------------------------------------------
// HistoryState — 音频列表 + 沉底输入框
// ------------------------------------------------------------------

function HistoryState({
  history, generating, pendingText, language, speed, refAudio, error,
  onLanguageChange, onSpeedChange, onRefAudioUpload, onRefAudioRemove,
  onSend, currentInput, onInputChange, scrollRef,
}: {
  history: TtsHistoryItem[];
  generating: boolean;
  pendingText: string;
  language: string;
  speed: number;
  refAudio: RefAudio | null;
  error: string | null;
  onLanguageChange: (v: string) => void;
  onSpeedChange: (v: number) => void;
  onRefAudioUpload: (file: File) => void;
  onRefAudioRemove: () => void;
  onSend: () => void;
  currentInput: string;
  onInputChange: (v: string) => void;
  scrollRef: React.RefObject<HTMLDivElement | null>;
}) {
  return (
    <div className="flex-1 flex flex-col min-h-0">
      <div ref={scrollRef} className="flex-1 overflow-y-auto">
        <div className="w-full flex justify-center">
          <div style={{ width: '100%', maxWidth: '720px', padding: '32px 24px 32px', display: 'flex', flexDirection: 'column', gap: '40px' }}>
            {history.map((item) => (
              <div key={item.id} style={{ display: 'flex', flexDirection: 'column', gap: '40px' }}>
                <Bubble role="user" content={item.text} />
                <Bubble role="assistant" content={<AudioCard item={item} />} />
              </div>
            ))}
            {generating && pendingText && (
              <div key="pending" style={{ display: 'flex', flexDirection: 'column', gap: '40px' }}>
                <Bubble role="user" content={pendingText} />
                <Bubble role="assistant" isPending={true} />
              </div>
            )}
          </div>
        </div>
      </div>
      <div style={{ width: '100%', flexShrink: 0, padding: '8px 24px 20px', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
        <div style={{ width: '100%', maxWidth: '680px' }}>
          {error && <ErrorBanner message={error} />}
          <TtsInputPill
            generating={generating}
            language={language}
            speed={speed}
            refAudio={refAudio}
            onLanguageChange={onLanguageChange}
            onSpeedChange={onSpeedChange}
            onRefAudioUpload={onRefAudioUpload}
            onRefAudioRemove={onRefAudioRemove}
            onSend={onSend}
            currentInput={currentInput}
            onInputChange={onInputChange}
          />
        </div>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------
// TtsView — 主组件
// ------------------------------------------------------------------

export function TtsView({
  model,
  currentSessionId, onSessionCreated,
}: {
  model: string;
  currentSessionId: number | null;
  onSessionCreated: (id: number) => void;
}) {
  const [history, setHistory] = useState<TtsHistoryItem[]>([]);
  const [generating, setGenerating] = useState(false);
  const [pendingText, setPendingText] = useState('');
  const [input, setInput] = useState('');
  const [language, setLanguage] = useState('zh');
  const [speed, setSpeed] = useState(1.0);
  const [refAudio, setRefAudio] = useState<RefAudio | null>(null);
  const [error, setError] = useState<string | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const errorTimerRef = useRef<ReturnType<typeof setTimeout>>(undefined);

  // 会话 ID ref
  const sessionIdRef = useRef<number | null>(currentSessionId);
  sessionIdRef.current = currentSessionId;

  // 当 currentSessionId 真正变化时（非 generating 触发），加载历史消息
  const prevSessionRef = useRef<number | null>(currentSessionId);
  useEffect(() => {
    if (currentSessionId === prevSessionRef.current && history.length > 0) return;
    prevSessionRef.current = currentSessionId;

    if (!currentSessionId || generating) {
      if (!currentSessionId) setHistory([]);
      return;
    }
    let cancelled = false;
    api.getSessionMessages(currentSessionId).then((data) => {
      if (cancelled) return;
      const restored: TtsHistoryItem[] = [];
      const { messages } = data;
      for (let i = 0; i < messages.length; i++) {
        const m = messages[i];
        if (m.role === 'assistant' && m.metadata?.audio_path) {
          // 向上找最近的 user 消息提取提示词，避免显示 '[语音]'
          const userMsg = i > 0 && messages[i - 1].role === 'user' ? messages[i - 1] : null;
          restored.push({
            id: uid(),
            text: userMsg ? userMsg.content : m.content,
            language: (m.metadata.language as string) || 'zh',
            speed: (m.metadata.speed as number) || 1.0,
            audioUrl: (m.metadata.audio_path as string) || '',
            refAudioName: undefined,
            timestamp: m.created_at ? new Date(m.created_at).getTime() : Date.now(),
          });
        }
      }
      setHistory(restored);
    }).catch(() => {});
    return () => { cancelled = true; };
  }, [currentSessionId, generating]);

  // 自动滚动到底部
  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [history.length]);

  // 显示错误，5 秒后自动消失
  const showError = useCallback((msg: string) => {
    setError(msg);
    if (errorTimerRef.current) clearTimeout(errorTimerRef.current);
    errorTimerRef.current = setTimeout(() => setError(null), 5000);
  }, []);

  // 清理 timer
  useEffect(() => {
    return () => { if (errorTimerRef.current) clearTimeout(errorTimerRef.current); };
  }, []);

  // 上传参考音频
  const handleRefAudioUpload = useCallback(async (file: File) => {
    setRefAudio({ file, uploading: true });

    try {
      const result = await api.uploadAudio(file);
      setRefAudio({ file, serverPath: result.path, uploading: false });
    } catch (err) {
      setRefAudio({ file, uploading: false, error: String(err) });
    }
  }, []);

  // 移除参考音频
  const handleRefAudioRemove = useCallback(() => {
    setRefAudio(null);
  }, []);

  // 生成语音
  const handleSend = useCallback(async () => {
    const text = input.trim();
    if (!text || generating || !model) return;

    // 检查参考音频是否还在上传
    if (refAudio?.uploading) return;

    // 如果没有当前会话，自动创建
    let activeSessionId = sessionIdRef.current;
    if (!activeSessionId) {
      try {
        const session = await api.createSession(text.slice(0, 50) || '语音克隆', 'tts', model);
        activeSessionId = session.id;
        sessionIdRef.current = session.id;
        onSessionCreated(session.id);
      } catch {
        // 创建会话失败不阻断生成
      }
    }

    setGenerating(true);
    setPendingText(text);
    setInput('');

    try {
      const blob = await api.generateTts(
        model,
        text,
        language,
        speed,
        'default',
        refAudio?.serverPath,
        activeSessionId,
      );

      const audioUrl = URL.createObjectURL(blob);
      const newItem: TtsHistoryItem = {
        id: uid(),
        text,
        language,
        speed,
        audioUrl,
        refAudioName: refAudio?.file.name,
        timestamp: Date.now(),
      };

      setHistory((prev) => [...prev, newItem]);
    } catch (err) {
      // 恢复输入
      setInput(text);
      const msg = err instanceof Error ? err.message : String(err);
      // 提取 API 返回的错误详情
      const match = msg.match(/API \d+: (.+)/);
      showError(match ? match[1] : `语音合成失败: ${msg}`);
      console.error('[TTS] 生成失败:', err);
    } finally {
      setGenerating(false);
      setPendingText('');
    }
  }, [input, generating, model, language, speed, refAudio, onSessionCreated]);

  const shared = {
    generating,
    language,
    speed,
    refAudio,
    error,
    onLanguageChange: setLanguage,
    onSpeedChange: setSpeed,
    onRefAudioUpload: handleRefAudioUpload,
    onRefAudioRemove: handleRefAudioRemove,
    onSend: handleSend,
    currentInput: input,
    onInputChange: setInput,
  };

  return history.length === 0 && !generating
    ? <EmptyState {...shared} />
    : <HistoryState {...shared} history={history} pendingText={pendingText} scrollRef={scrollRef} />;
}
