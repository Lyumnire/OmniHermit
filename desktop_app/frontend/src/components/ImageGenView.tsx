/**
 * ImageGenView — AI 绘图界面（对话式布局）
 *
 * 布局：
 * - EmptyState：居中问候 + 浮动输入框（无消息时）
 * - GenState：对话消息流 + 沉底输入框（有消息时）
 *   - 用户消息：右对齐气泡（同 ChatView）
 *   - AI 消息：左对齐，包含图片 + 标签
 *
 * 输入框：
 * - 左侧 "..." 按钮 → 展开/收起参数设置面板
 * - 中间 textarea 输入提示词
 * - 右侧正向/反向切换按钮 → 仅 hover 显示背景
 * - 最右侧提交按钮
 */

import {
  memo, useCallback, useEffect, useRef, useState,
  type KeyboardEvent, type ChangeEvent,
} from 'react';
import {
  ArrowUp, Loader2, Settings2, ChevronRight,
  Download, Check,
} from 'lucide-react';

import { api } from '@/lib/api_client';

// ------------------------------------------------------------------
// Types
// ------------------------------------------------------------------

interface GeneratedImage {
  id: string;
  base64: string;
  imageUrl?: string;  // 历史图片通过 URL 加载
  width: number;
  height: number;
  prompt: string;
  negativePrompt: string;
  timestamp: number;
  params: ImageParams;
  actualSeed: number;
}

interface ImageParams {
  width: number;
  height: number;
  steps: number;
  guidanceScale: number;
  sampler: string;
  seed: number;
}

interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  negativeContent?: string;
  imageData?: GeneratedImage;
  generating?: boolean;
  previewBase64?: string;
  genStep?: number;
  genTotal?: number;
}

// ------------------------------------------------------------------
// 常量
// ------------------------------------------------------------------

const SAMPLER_OPTIONS = [
  { value: 'default', label: '默认' },
  { value: 'euler_a', label: 'Euler a' },
  { value: 'euler', label: 'Euler' },
  { value: 'dpm++_2m', label: 'DPM++ 2M' },
  { value: 'dpm++_sde', label: 'DPM++ SDE' },
  { value: 'ddim', label: 'DDIM' },
  { value: 'pndm', label: 'PNDM' },
  { value: 'unipc', label: 'UniPC' },
];

const DEFAULT_PARAMS: ImageParams = {
  width: 512,
  height: 512,
  steps: 30,
  guidanceScale: 7.5,
  sampler: 'default',
  seed: -1,
};

let _id = 0;
const uid = () => `img${++_id}`;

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
        position: 'relative',
        width: '100%',
        height: '28px',
        display: 'flex',
        alignItems: 'center',
        cursor: 'pointer',
        userSelect: 'none',
      }}
    >
      {/* 轨道背景 */}
      <div style={{
        position: 'absolute',
        left: 0, right: 0,
        height: '4px',
        borderRadius: '2px',
        background: 'rgba(148,163,184,0.15)',
      }} />
      {/* 已填充部分 */}
      <div style={{
        position: 'absolute',
        left: 0,
        width: `${pct}%`,
        height: '4px',
        borderRadius: '2px',
        background: dragging ? '#334155' : '#64748b',
        transition: dragging ? 'none' : 'background 0.15s',
      }} />
      {/* 滑块 */}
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
// CustomSelect — 自定义下拉选择
// ------------------------------------------------------------------

function CustomSelect({
  value, onChange, options,
}: {
  value: string;
  onChange: (v: string) => void;
  options: { value: string; label: string }[];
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
        <span>{selected?.label ?? value}</span>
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
// SizeInput — 宽高数字输入框
// ------------------------------------------------------------------

function SizeInput({
  label, value, onChange,
}: {
  label: string;
  value: number;
  onChange: (v: number) => void;
}) {
  const [text, setText] = useState(String(value));
  const [editing, setEditing] = useState(false);

  // 外部值变化时同步（非编辑状态）
  useEffect(() => {
    if (!editing) setText(String(value));
  }, [value, editing]);

  const commit = () => {
    setEditing(false);
    const n = parseInt(text, 10);
    if (!isNaN(n)) {
      const clamped = Math.max(128, Math.min(2048, Math.round(n / 64) * 64));
      onChange(clamped);
      setText(String(clamped));
    } else {
      setText(String(value));
    }
  };

  return (
    <div>
      <label style={{ fontSize: '12px', fontWeight: 500, color: '#64748b', marginBottom: '6px', display: 'block' }}>
        {label}
      </label>
      <div style={{ position: 'relative' }}>
        <input
          type="number"
          value={text}
          onFocus={() => setEditing(true)}
          onBlur={commit}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => { if (e.key === 'Enter') (e.target as HTMLInputElement).blur(); }}
          min={128}
          max={2048}
          step={64}
          style={{
            width: '100%',
            height: '36px',
            padding: '0 28px 0 12px',
            borderRadius: '10px',
            border: '1px solid rgba(148,163,184,0.18)',
            background: 'rgba(255,255,255,0.7)',
            fontSize: '13px',
            color: '#334155',
            outline: 'none',
            transition: 'border-color 0.15s',
            MozAppearance: 'textfield',
          }}
          onFocusCapture={(e) => { e.currentTarget.style.borderColor = 'rgba(100,116,139,0.4)'; }}
          onBlurCapture={(e) => { e.currentTarget.style.borderColor = 'rgba(148,163,184,0.18)'; }}
        />
        <span style={{
          position: 'absolute', right: '10px', top: '50%', transform: 'translateY(-50%)',
          fontSize: '11px', color: '#94a3b8', pointerEvents: 'none',
        }}>px</span>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------
// SettingsPanel — 参数配置面板
// ------------------------------------------------------------------

function SettingsPanel({
  params, onParamsChange, onClose,
}: {
  params: ImageParams;
  onParamsChange: (p: ImageParams) => void;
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

  const update = (partial: Partial<ImageParams>) => {
    onParamsChange({ ...params, ...partial });
  };

  return (
    <div
      ref={panelRef}
      className="animate-fade-in-up"
      style={{
        position: 'absolute',
        bottom: 'calc(100% + 12px)',
        left: 0,
        width: '320px',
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
        <span style={{ fontSize: '14px', fontWeight: 600, color: '#334155' }}>生成参数</span>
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

      {/* 输出尺寸 — 两个输入框 */}
      <div style={{ marginBottom: '18px' }}>
        <label style={{ fontSize: '12px', fontWeight: 500, color: '#64748b', marginBottom: '8px', display: 'block' }}>
          输出尺寸
        </label>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
          <SizeInput label="宽度" value={params.width} onChange={(v) => update({ width: v })} />
          <SizeInput label="高度" value={params.height} onChange={(v) => update({ height: v })} />
        </div>
      </div>

      {/* 迭代步数 */}
      <div style={{ marginBottom: '18px' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '6px' }}>
          <label style={{ fontSize: '12px', fontWeight: 500, color: '#64748b' }}>迭代步数</label>
          <span style={{ fontSize: '12px', fontWeight: 600, color: '#334155' }}>{params.steps}</span>
        </div>
        <CustomSlider value={params.steps} onChange={(v) => update({ steps: v })} min={1} max={100} step={1} />
      </div>

      {/* CFG 引导强度 */}
      <div style={{ marginBottom: '18px' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '6px' }}>
          <label style={{ fontSize: '12px', fontWeight: 500, color: '#64748b' }}>CFG 引导强度</label>
          <span style={{ fontSize: '12px', fontWeight: 600, color: '#334155' }}>{params.guidanceScale}</span>
        </div>
        <CustomSlider value={params.guidanceScale} onChange={(v) => update({ guidanceScale: v })} min={1} max={30} step={0.5} />
      </div>

      {/* 采样方法 */}
      <div>
        <label style={{ fontSize: '12px', fontWeight: 500, color: '#64748b', marginBottom: '6px', display: 'block' }}>
          采样方法
        </label>
        <CustomSelect value={params.sampler} onChange={(v) => update({ sampler: v })} options={SAMPLER_OPTIONS} />
      </div>

      {/* 种子 */}
      <div style={{ marginTop: '14px' }}>
        <label style={{ fontSize: '12px', fontWeight: 500, color: '#64748b', marginBottom: '6px', display: 'block' }}>
          种子（Seed）
        </label>
        <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
          <input
            type="text"
            inputMode="numeric"
            value={params.seed}
            onChange={(e) => {
              const n = parseInt(e.target.value, 10);
              update({ seed: isNaN(n) ? -1 : n });
            }}
            style={{
              flex: 1,
              height: '36px',
              padding: '0 12px',
              borderRadius: '10px',
              border: '1px solid rgba(148,163,184,0.18)',
              background: 'rgba(255,255,255,0.7)',
              fontSize: '13px',
              color: '#334155',
              outline: 'none',
              transition: 'border-color 0.15s',
            }}
            onFocus={(e) => { e.currentTarget.style.borderColor = 'rgba(100,116,139,0.4)'; }}
            onBlur={(e) => { e.currentTarget.style.borderColor = 'rgba(148,163,184,0.18)'; }}
          />
          <button
            type="button"
            onClick={() => update({ seed: Math.floor(Math.random() * 2147483647) })}
            style={{
              height: '36px',
              padding: '0 14px',
              borderRadius: '10px',
              border: '1px solid rgba(148,163,184,0.18)',
              background: 'rgba(255,255,255,0.7)',
              fontSize: '12px',
              fontWeight: 500,
              color: '#475569',
              cursor: 'pointer',
              transition: 'all 0.15s',
              whiteSpace: 'nowrap',
            }}
            onMouseEnter={(e) => { e.currentTarget.style.background = 'rgba(148,163,184,0.1)'; }}
            onMouseLeave={(e) => { e.currentTarget.style.background = 'rgba(255,255,255,0.7)'; }}
          >
            随机
          </button>
        </div>
        <div style={{ fontSize: '11px', color: '#94a3b8', marginTop: '4px' }}>
          固定种子可复现相同图片
        </div>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------
// AiMessage — AI 回复（左对齐，含图片 + 标签 + 预览）
// ------------------------------------------------------------------

const AiMessage = memo(function AiMessage({ msg }: { msg: Message }) {
  const [downloaded, setDownloaded] = useState(false);
  const [showNegative, setShowNegative] = useState(false);
  const item = msg.imageData;

  const handleDownload = useCallback(() => {
    if (!item) return;
    const a = document.createElement('a');
    a.href = item.imageUrl || `data:image/png;base64,${item.base64}`;
    a.download = `omnihermit_${item.id}.png`;
    a.click();
    setDownloaded(true);
    setTimeout(() => setDownloaded(false), 1500);
  }, [item]);

  const isPreview = msg.generating && !item;
  const displayPrompt = item ? (showNegative ? item.negativePrompt : item.prompt) : '';
  const hasNegative = item ? !!item.negativePrompt : false;

  // 预览图或最终图的宽高比
  const imgWidth = item?.width ?? 512;
  const imgHeight = item?.height ?? 512;

  return (
    <div style={{ width: '100%', display: 'flex', alignItems: 'flex-start', minWidth: 0 }} className="msg-enter">
      <div style={{ flex: 1, minWidth: 0, maxWidth: '340px' }}>
        {/* 图片容器 — 预览和最终图共用同一个容器 */}
        <div
          style={{
            borderRadius: '16px',
            overflow: 'hidden',
            border: '1px solid rgba(148,163,184,0.1)',
            background: 'rgba(255,255,255,0.5)',
            backdropFilter: 'blur(12px)',
            boxShadow: isPreview ? '0 4px 24px rgba(0,0,0,0.04)' : '0 4px 24px rgba(0,0,0,0.06)',
            transition: 'box-shadow 0.3s',
          }}
        >
          {isPreview && msg.previewBase64 ? (
            /* 生成中：预览图 + 进度条 */
            <>
              <img
                src={`data:image/jpeg;base64,${msg.previewBase64}`}
                alt="生成预览"
                style={{ width: '100%', display: 'block', aspectRatio: `${imgWidth} / ${imgHeight}`, objectFit: 'cover' }}
              />
              <div style={{ padding: '10px 14px', display: 'flex', alignItems: 'center', gap: '10px' }}>
                <div style={{ flex: 1, height: '3px', borderRadius: '2px', background: 'rgba(148,163,184,0.15)', overflow: 'hidden' }}>
                  <div style={{
                    height: '100%', borderRadius: '2px',
                    background: 'linear-gradient(90deg, #64748b, #334155)',
                    width: `${msg.genTotal ? Math.round((msg.genStep ?? 0) / msg.genTotal * 100) : 0}%`,
                    transition: 'width 0.3s ease',
                  }} />
                </div>
                <span style={{ fontSize: '11px', color: '#94a3b8', fontWeight: 500, whiteSpace: 'nowrap' }}>
                  {msg.genStep}/{msg.genTotal}
                </span>
              </div>
            </>
          ) : item ? (
            /* 生成完成：最终图 + 标签 */
            <>
              <img
                src={item.imageUrl || `data:image/png;base64,${item.base64}`}
                alt={item.prompt}
                style={{ width: '100%', display: 'block', aspectRatio: `${item.width} / ${item.height}`, objectFit: 'cover' }}
              />
              <div style={{ padding: '12px 14px' }}>
                <div style={{
                  fontSize: '13px', color: '#475569', lineHeight: 1.5,
                  overflow: 'hidden', textOverflow: 'ellipsis',
                  display: '-webkit-box', WebkitLineClamp: 2, WebkitBoxOrient: 'vertical',
                  marginBottom: '8px',
                }}>
                  {displayPrompt || item.prompt}
                </div>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                    <span style={{ fontSize: '11px', color: '#94a3b8' }}>{item.width}×{item.height}</span>
                    <span style={{ fontSize: '11px', color: '#cbd5e1' }}>·</span>
                    <span style={{ fontSize: '11px', color: '#94a3b8' }}>{item.params.steps}步</span>
                    <span style={{ fontSize: '11px', color: '#cbd5e1' }}>·</span>
                    <span style={{ fontSize: '11px', color: '#94a3b8' }}>#{item.actualSeed}</span>
                    {hasNegative && (
                      <>
                        <span style={{ fontSize: '11px', color: '#cbd5e1' }}>·</span>
                        <button
                          onClick={() => setShowNegative((v) => !v)}
                          style={{ fontSize: '11px', color: '#94a3b8', background: 'transparent', border: 'none', cursor: 'pointer', padding: 0 }}
                          title={showNegative ? '当前显示反向提示词，点击切换到正向' : '当前显示正向提示词，点击切换到反向'}
                        >
                          {showNegative ? '反向' : '正向'}
                        </button>
                      </>
                    )}
                  </div>
                  <button
                    onClick={handleDownload}
                    style={{
                      width: '28px', height: '28px', borderRadius: '8px',
                      display: 'flex', alignItems: 'center', justifyContent: 'center',
                      border: 'none', cursor: 'pointer', background: 'transparent',
                      color: '#64748b', transition: 'all 0.15s',
                    }}
                    onMouseEnter={(e) => { e.currentTarget.style.background = 'rgba(148,163,184,0.12)'; }}
                    onMouseLeave={(e) => { e.currentTarget.style.background = 'transparent'; }}
                    title="下载"
                  >
                    {downloaded ? <Check size={14} /> : <Download size={14} />}
                  </button>
                </div>
              </div>
            </>
          ) : null}
        </div>
      </div>
    </div>
  );
});

// ------------------------------------------------------------------
// ImageInputPill — 绘图输入框
// ------------------------------------------------------------------

function ImageInputPill({
  generating, promptMode, onPromptModeSwitch,
  params, onParamsChange, onSend, currentInput, onInputChange,
}: {
  generating: boolean;
  promptMode: 'positive' | 'negative';
  onPromptModeSwitch: () => void;
  params: ImageParams;
  onParamsChange: (p: ImageParams) => void;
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

  const canSend = currentInput.trim() && !generating;
  const isPositive = promptMode === 'positive';

  return (
    <div style={{ position: 'relative', width: '100%' }}>
      {/* 设置面板 */}
      {showSettings && (
        <SettingsPanel
          params={params}
          onParamsChange={onParamsChange}
          onClose={() => setShowSettings(false)}
        />
      )}

      {/* 输入框主体 — 与 ChatView InputPill 统一规范 */}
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
        {/* "..." 设置按钮 — 单行时在左侧，多行时在底部 */}
        {!isMultiline && (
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
            title="生成参数"
          >
            <Settings2 size={18} strokeWidth={2} />
          </button>
        )}

        {/* 文本输入区 */}
        <textarea
          ref={textareaRef}
          value={currentInput}
          onChange={handleInput}
          onKeyDown={handleKeyDown}
          onFocus={() => setFocused(true)}
          onBlur={() => setFocused(false)}
          placeholder={isPositive ? '输入正向提示词…' : '输入反向提示词（可选）…'}
          rows={1}
          className="w-full bg-transparent text-[15px] text-slate-800 placeholder-slate-400/50 resize-none focus:outline-none leading-[1.6] min-h-[28px] py-1"
          style={{ maxHeight: 160, flex: isMultiline ? undefined : 1 }}
          disabled={generating}
        />

        {/* 多行时：底部按钮栏 */}
        {isMultiline && (
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginTop: '4px' }}>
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
              title="生成参数"
            >
              <Settings2 size={18} strokeWidth={2} />
            </button>
            {/* 右侧：正向/反向切换 + 发送按钮 */}
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <button
                type="button"
                onClick={onPromptModeSwitch}
                style={{
                  flexShrink: 0,
                  height: '28px',
                  padding: '0 10px',
                  borderRadius: '14px',
                  border: 'none',
                  cursor: 'pointer',
                  background: 'transparent',
                  fontSize: '12px',
                  fontWeight: 500,
                  color: '#64748b',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '4px',
                  transition: 'all 0.15s',
                }}
                onMouseEnter={(e) => {
                  e.currentTarget.style.background = 'rgba(15,23,42,0.06)';
                }}
                onMouseLeave={(e) => {
                  e.currentTarget.style.background = 'transparent';
                }}
                title={isPositive ? '当前：正向，点击切换到反向' : '当前：反向，点击切换到正向'}
              >
                {isPositive ? '正向' : '反向'}
                <ChevronRight size={12} />
              </button>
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
          </div>
        )}

        {/* 单行时：正向/反向切换 + 发送按钮 */}
        {!isMultiline && (
          <>
            {/* 正向/反向切换 — 仅 hover 显示背景 */}
            <button
              type="button"
              onClick={onPromptModeSwitch}
              style={{
                flexShrink: 0,
                height: '28px',
                padding: '0 10px',
                borderRadius: '14px',
                border: 'none',
                cursor: 'pointer',
                background: 'transparent',
                fontSize: '12px',
                fontWeight: 500,
                color: '#64748b',
                display: 'flex',
                alignItems: 'center',
                gap: '4px',
                transition: 'all 0.15s',
              }}
              onMouseEnter={(e) => {
                e.currentTarget.style.background = 'rgba(15,23,42,0.06)';
              }}
              onMouseLeave={(e) => {
                e.currentTarget.style.background = 'transparent';
              }}
              title={isPositive ? '当前：正向，点击切换到反向' : '当前：反向，点击切换到正向'}
            >
              {isPositive ? '正向' : '反向'}
              <ChevronRight size={12} />
            </button>

            {/* 发送按钮 */}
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
      </div>
    </div>
  );
}

// ------------------------------------------------------------------
// GeneratingPreview — 生成中实时预览 + 进度条
// ------------------------------------------------------------------

// @ts-ignore - 预留组件
function GeneratingPreview({
  step, total, preview,
}: {
  step: number;
  total: number;
  preview: string;
}) {
  const pct = total > 0 ? Math.round((step / total) * 100) : 0;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '12px' }} className="animate-fade-in">
      {/* 预览图 */}
      <div
        style={{
          borderRadius: '16px',
          overflow: 'hidden',
          border: '1px solid rgba(148,163,184,0.1)',
          boxShadow: '0 4px 24px rgba(0,0,0,0.06)',
          maxWidth: '400px',
          width: '100%',
        }}
      >
        <img
          src={`data:image/jpeg;base64,${preview}`}
          alt="生成预览"
          style={{
            width: '100%',
            display: 'block',
          }}
        />
      </div>
      {/* 进度条 */}
      <div style={{ width: '240px', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '6px' }}>
        <div style={{ width: '100%', height: '3px', borderRadius: '2px', background: 'rgba(148,163,184,0.15)', overflow: 'hidden' }}>
          <div
            style={{
              height: '100%',
              borderRadius: '2px',
              background: 'linear-gradient(90deg, #64748b, #334155)',
              width: `${pct}%`,
              transition: 'width 0.3s ease',
            }}
          />
        </div>
        <span style={{ fontSize: '12px', color: '#94a3b8', fontWeight: 500 }}>
          {step} / {total} 步 · {pct}%
        </span>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------
// EmptyState — 居中问候
// ------------------------------------------------------------------

function EmptyState({
  generating,
  promptMode, onPromptModeSwitch,
  params, onParamsChange, onSend, currentInput, onInputChange,
}: {
  generating: boolean;
  promptMode: 'positive' | 'negative';
  onPromptModeSwitch: () => void;
  params: ImageParams;
  onParamsChange: (p: ImageParams) => void;
  onSend: () => void;
  currentInput: string;
  onInputChange: (v: string) => void;
}) {
  return (
    <div style={{ flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }} className="animate-fade-in">
      <div style={{ textAlign: 'center', marginBottom: '48px' }} className="animate-fade-in-up stagger-1">
        <h1 style={{ fontSize: '32px', fontWeight: 600, color: '#334155', letterSpacing: '-0.02em', lineHeight: 1.2 }}>
          描述你想要的画面
        </h1>
        <p style={{ fontSize: '15px', color: '#94a3b8', marginTop: '8px' }}>
          输入提示词，AI 为你生成精美图像
        </p>
      </div>
      <div style={{ width: '100%', padding: '0 24px', display: 'flex', flexDirection: 'column', alignItems: 'center' }} className="animate-fade-in-up stagger-2">
        <div style={{ width: '100%', maxWidth: '680px' }}>
          <ImageInputPill
            generating={generating}
            promptMode={promptMode}
            onPromptModeSwitch={onPromptModeSwitch}
            params={params}
            onParamsChange={onParamsChange}
            onSend={onSend}
            currentInput={currentInput}
            onInputChange={onInputChange}
          />
        </div>
        {!generating && (
          <div style={{ marginTop: '12px', fontSize: '12px', color: '#94a3b8', textAlign: 'center' }}>
            支持正向与反向提示词，点击左侧按钮调整生成参数
          </div>
        )}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------
// GenState — 对话消息流 + 沉底输入框
// ------------------------------------------------------------------

function GenState({
  messages, generating,
  promptMode, onPromptModeSwitch,
  params, onParamsChange, onSend, currentInput, onInputChange,
  scrollRef,
}: {
  messages: Message[];
  generating: boolean;
  promptMode: 'positive' | 'negative';
  onPromptModeSwitch: () => void;
  params: ImageParams;
  onParamsChange: (p: ImageParams) => void;
  onSend: () => void;
  currentInput: string;
  onInputChange: (v: string) => void;
  scrollRef: React.RefObject<HTMLDivElement | null>;
}) {
  return (
    <div className="flex-1 flex flex-col min-h-0">
      {/* 消息流 — flex justify-center 居中 */}
      <div ref={scrollRef} className="flex-1 overflow-y-auto">
        <div className="w-full flex justify-center">
          <div style={{ width: '100%', maxWidth: '720px', padding: '56px 24px 32px', display: 'flex', flexDirection: 'column', gap: '36px' }}>
            {messages.map((msg) => (
              msg.role === 'user' ? (
                /* 用户消息 — 右对齐气泡（同 ChatView） */
                <div key={msg.id} className="w-full flex justify-end msg-enter">
                  <div style={{
                    maxWidth: '80%',
                    background: '#e2e8f0',
                    color: '#1e293b',
                    borderRadius: '20px',
                    padding: '10px 20px',
                    fontSize: '15px',
                    lineHeight: 1.7,
                    wordBreak: 'break-word',
                    whiteSpace: 'pre-wrap',
                  }}>
                    <div style={{ fontSize: '15px', color: '#1e293b' }}>
                      <span style={{ fontWeight: 500 }}>正向：</span>{msg.content}
                    </div>
                    {msg.negativeContent && (
                      <div style={{ marginTop: '6px', paddingTop: '6px', borderTop: '1px solid rgba(148,163,184,0.2)', fontSize: '13px', color: '#64748b' }}>
                        <span style={{ fontWeight: 500 }}>反向：</span>{msg.negativeContent}
                      </div>
                    )}
                  </div>
                </div>
              ) : (
                /* AI 消息 — 左对齐 */
                <AiMessage key={msg.id} msg={msg} />
              )
            ))}
          </div>
        </div>
      </div>
      {/* 沉底浮动输入框 */}
      <div style={{ width: '100%', flexShrink: 0, padding: '8px 24px 20px', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
        <div style={{ width: '100%', maxWidth: '680px' }}>
          <ImageInputPill
            generating={generating}
            promptMode={promptMode}
            onPromptModeSwitch={onPromptModeSwitch}
            params={params}
            onParamsChange={onParamsChange}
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
// ImageGenView — 主组件
// ------------------------------------------------------------------

export function ImageGenView({
  model,
  currentSessionId, onSessionCreated,
}: {
  model: string;
  currentSessionId: number | null;
  onSessionCreated: (id: number) => void;
}) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [generating, setGenerating] = useState(false);
  const [params, setParams] = useState<ImageParams>(DEFAULT_PARAMS);
  const [promptMode, setPromptMode] = useState<'positive' | 'negative'>('positive');
  const [currentInput, setCurrentInput] = useState('');
  const scrollRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);

  // 会话 ID ref
  const sessionIdRef = useRef<number | null>(currentSessionId);
  sessionIdRef.current = currentSessionId;

  // 分别存储正向/反向已输入的内容，互不干扰
  const positiveInputRef = useRef('');
  const negativeInputRef = useRef('');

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
      const restored: Message[] = data.messages.map((m) => {
        const msg: Message = {
          id: uid(),
          role: m.role as 'user' | 'assistant',
          content: m.content,
        };
        // 从 metadata 恢复图片数据
        if (m.role === 'assistant' && m.metadata?.image_path) {
          const meta = m.metadata;
          msg.imageData = {
            id: uid(),
            base64: '',  // 通过 URL 加载
            imageUrl: meta.image_path as string,
            width: (meta.width as number) || 0,
            height: (meta.height as number) || 0,
            prompt: '',
            negativePrompt: (meta.negative_prompt as string) || '',
            timestamp: m.created_at ? new Date(m.created_at).getTime() : Date.now(),
            params: {
              steps: (meta.steps as number) || 30,
              guidanceScale: (meta.guidance_scale as number) || 7.5,
              width: (meta.width as number) || 512,
              height: (meta.height as number) || 512,
              sampler: (meta.sampler as string) || 'default',
              seed: (meta.seed as number) || -1,
            },
            actualSeed: (meta.seed as number) || 0,
          };
        }
        return msg;
      });
      setMessages(restored);
    }).catch(() => {});
    return () => { cancelled = true; };
  }, [currentSessionId, generating]);

  // 自动滚动到底部
  const scrollToBottom = useCallback(() => {
    const el = scrollRef.current;
    if (el) requestAnimationFrame(() => { el.scrollTop = el.scrollHeight; });
  }, []);
  useEffect(() => { scrollToBottom(); }, [messages, scrollToBottom]);

  const handlePromptModeSwitch = useCallback(() => {
    // 保存当前输入到当前模式的 ref，再加载目标模式的内容
    const loaded = promptMode === 'positive' ? negativeInputRef.current : positiveInputRef.current;
    if (promptMode === 'positive') {
      positiveInputRef.current = currentInput;
    } else {
      negativeInputRef.current = currentInput;
    }
    setPromptMode(promptMode === 'positive' ? 'negative' : 'positive');
    setCurrentInput(loaded);
  }, [promptMode, currentInput]);

  const handleSend = useCallback(async () => {
    const text = currentInput.trim();
    if (!text || generating || !model) return;

    // 保存当前输入到对应 ref，构建最终 prompts
    if (promptMode === 'positive') {
      positiveInputRef.current = text;
    } else {
      negativeInputRef.current = text;
    }
    const finalPrompts = { positive: positiveInputRef.current, negative: negativeInputRef.current };

    // 如果没有当前会话，自动创建
    let activeSessionId = sessionIdRef.current;
    if (!activeSessionId) {
      try {
        const session = await api.createSession(text.slice(0, 50) || 'AI 绘图', 'image', model);
        activeSessionId = session.id;
        sessionIdRef.current = session.id;
        onSessionCreated(session.id);
      } catch {
        // 创建会话失败不阻断生成
      }
    }

    // 添加用户消息 + AI 空消息
    const userMsgId = uid();
    const aiMsgId = uid();
    const userMsg: Message = { id: userMsgId, role: 'user', content: finalPrompts.positive, negativeContent: finalPrompts.negative || undefined };
    const aiMsg: Message = { id: aiMsgId, role: 'assistant', content: '', generating: true };

    setMessages((prev) => [...prev, userMsg, aiMsg]);
    setGenerating(true);
    setCurrentInput('');
    positiveInputRef.current = '';
    negativeInputRef.current = '';

    const abortController = new AbortController();
    abortRef.current = abortController;

    try {
      for await (const event of api.generateImageStream(
        model,
        finalPrompts.positive,
        finalPrompts.negative,
        params.steps,
        params.width,
        params.height,
        params.guidanceScale,
        params.sampler,
        params.seed,
        abortController.signal,
        activeSessionId,
      )) {
        if (event.type === 'progress') {
          // 更新 AI 消息的预览
          setMessages((prev) => prev.map((m) =>
            m.id === aiMsgId
              ? { ...m, previewBase64: event.preview ?? m.previewBase64, genStep: event.step, genTotal: event.total }
              : m
          ));
        } else if (event.type === 'complete') {
          const imageData: GeneratedImage = {
            id: uid(),
            base64: event.image,
            width: event.width,
            height: event.height,
            prompt: finalPrompts.positive,
            negativePrompt: finalPrompts.negative,
            timestamp: Date.now(),
            params: { ...params },
            actualSeed: event.seed,
          };
          // 更新 AI 消息为完成状态
          setMessages((prev) => prev.map((m) =>
            m.id === aiMsgId
              ? { ...m, generating: false, imageData, previewBase64: undefined }
              : m
          ));
        } else if (event.type === 'error') {
          throw new Error(event.message);
        }
      }
    } catch (e: any) {
      if (e.name !== 'AbortError') {
        // 恢复输入
        if (promptMode === 'positive') {
          positiveInputRef.current = text;
        } else {
          negativeInputRef.current = text;
        }
        setCurrentInput(text);
        setPromptMode(promptMode);
        // 移除失败的 AI 消息
        setMessages((prev) => prev.filter((m) => m.id !== aiMsgId));
      }
    } finally {
      setGenerating(false);
      abortRef.current = null;
    }
  }, [currentInput, generating, model, promptMode, params, onSessionCreated]);

  const shared = {
    generating,
    promptMode,
    onPromptModeSwitch: handlePromptModeSwitch,
    params,
    onParamsChange: setParams,
    onSend: handleSend,
    currentInput,
    onInputChange: setCurrentInput,
  };

  return messages.length === 0 && !generating
    ? <EmptyState {...shared} />
    : <GenState {...shared} messages={messages} scrollRef={scrollRef} />;
}
