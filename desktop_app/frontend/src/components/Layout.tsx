/**
 * Layout — Liquid Crystal 液态玻璃布局。
 *
 * 结构：
 * ┌─ Sidebar ─┬─ Header ─────────────────┐
 * │            │                           │
 * │            ├─ Main (flex-1) ──────────┤
 * │            │  ┌─ w-full ────────────┐ │
 * │            │  │ max-w + mx-auto     │ │
 * │            │  │ (居中内容)           │ │
 * │            │  └─────────────────────┘ │
 * └────────────┴───────────────────────────┘
 */

import { type ReactNode } from 'react';
import {
  MessageSquare, ImageIcon, Video, Mic, Settings,
} from 'lucide-react';
import {
  Select, SelectContent, SelectItem, SelectTrigger, SelectValue,
} from '@/components/ui/select';

export type Modality = 'llm' | 'image' | 'video' | 'tts';

const NAV: { key: Modality; label: string; icon: typeof MessageSquare }[] = [
  { key: 'llm', label: '智能对话', icon: MessageSquare },
  { key: 'image', label: 'AI 绘图', icon: ImageIcon },
  { key: 'video', label: '视频生成', icon: Video },
  { key: 'tts', label: '语音克隆', icon: Mic },
];

// ------------------------------------------------------------------
// Sidebar — 磨砂玻璃，统一内边距 + 呼吸感
// ------------------------------------------------------------------

function Sidebar({ active, onSelect }: { active: Modality; onSelect: (m: Modality) => void }) {
  return (
    <aside
      style={{
        width: '232px',
        height: '100%',
        display: 'flex',
        flexDirection: 'column',
        flexShrink: 0,
        background: 'rgba(255,255,255,0.35)',
        backdropFilter: 'blur(24px)',
        WebkitBackdropFilter: 'blur(24px)',
        borderRight: '1px solid rgba(255,255,255,0.5)',
        padding: '20px 12px',
        gap: '4px',
      }}
    >
      {/* Brand */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '10px', padding: '4px 10px', height: '44px', flexShrink: 0 }}>
        <img src="/omnihermit.svg" alt="OmniHermit" style={{ width: '28px', height: '28px', borderRadius: '8px' }} />
        <div style={{ fontSize: '16px', fontWeight: 600, color: '#1e293b', letterSpacing: '-0.01em' }}>OmniHermit</div>
      </div>

      {/* Divider */}
      <div style={{ height: '1px', margin: '8px 10px', background: 'linear-gradient(to right, transparent, rgba(148,163,184,0.25), transparent)' }} />

      {/* Nav */}
      <nav style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: '2px', overflowY: 'auto', padding: '4px 0' }}>
        <div style={{ fontSize: '11px', fontWeight: 600, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.12em', padding: '8px 12px 10px' }}>
          功能
        </div>
        {NAV.map(({ key, label, icon: Icon }) => {
          const isActive = active === key;
          return (
            <button
              key={key}
              onClick={() => onSelect(key)}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '10px',
                width: '100%',
                padding: '9px 12px',
                fontSize: '14px',
                fontWeight: 500,
                borderRadius: '10px',
                border: 'none',
                cursor: 'pointer',
                transition: 'all 0.15s ease',
                background: isActive ? 'rgba(15,23,42,0.06)' : 'transparent',
                color: isActive ? '#1e293b' : '#64748b',
              }}
              onMouseEnter={(e) => {
                if (!isActive) e.currentTarget.style.background = 'rgba(255,255,255,0.4)';
              }}
              onMouseLeave={(e) => {
                if (!isActive) e.currentTarget.style.background = 'transparent';
              }}
            >
              <Icon size={16} style={{ color: isActive ? '#1e293b' : '#94a3b8', flexShrink: 0 }} />
              {label}
            </button>
          );
        })}
      </nav>

      {/* Divider */}
      <div style={{ height: '1px', margin: '8px 10px', background: 'linear-gradient(to right, transparent, rgba(148,163,184,0.25), transparent)' }} />

      {/* Footer */}
      <div style={{ padding: '4px 0', flexShrink: 0 }}>
        <button
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '10px',
            width: '100%',
            padding: '9px 12px',
            fontSize: '14px',
            fontWeight: 500,
            borderRadius: '10px',
            border: 'none',
            cursor: 'pointer',
            background: 'transparent',
            color: '#94a3b8',
            transition: 'all 0.15s ease',
          }}
          onMouseEnter={(e) => {
            e.currentTarget.style.background = 'rgba(255,255,255,0.4)';
            e.currentTarget.style.color = '#475569';
          }}
          onMouseLeave={(e) => {
            e.currentTarget.style.background = 'transparent';
            e.currentTarget.style.color = '#94a3b8';
          }}
        >
          <Settings size={16} style={{ flexShrink: 0 }} />
          设置
        </button>
      </div>
    </aside>
  );
}

// ------------------------------------------------------------------
// Header — 极薄透明条
// ------------------------------------------------------------------

function Header({
  models, selectedModel, onModelChange,
}: {
  models: Record<string, unknown>;
  selectedModel: string;
  onModelChange: (m: string) => void;
}) {
  const names = Object.keys(models);

  return (
    <header
      style={{
        height: '52px',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        paddingLeft: '32px',
        paddingRight: '24px',
        flexShrink: 0,
        background: 'rgba(255,255,255,0.25)',
        backdropFilter: 'blur(24px)',
        WebkitBackdropFilter: 'blur(24px)',
        borderBottom: '1px solid rgba(255,255,255,0.45)',
      }}
    >
      {/* Model selector — 默认无边框，hover 出现玻璃背景 */}
      <Select
        value={selectedModel}
        onValueChange={(v) => { if (v && v !== '__empty') onModelChange(v); }}
      >
        <SelectTrigger
          className="group/select"
          style={{
            width: 'auto',
            minWidth: '160px',
            height: '36px',
            padding: '6px 12px',
            fontSize: '15px',
            fontWeight: 500,
            color: '#334155',
            background: 'transparent',
            border: '1px solid transparent',
            borderRadius: '12px',
            transition: 'all 0.2s ease',
            cursor: 'pointer',
          }}
          onMouseEnter={(e) => {
            e.currentTarget.style.background = 'rgba(255,255,255,0.5)';
            e.currentTarget.style.borderColor = 'rgba(255,255,255,0.6)';
          }}
          onMouseLeave={(e) => {
            e.currentTarget.style.background = 'transparent';
            e.currentTarget.style.borderColor = 'transparent';
          }}
        >
          <SelectValue placeholder="选择模型" />
        </SelectTrigger>
        <SelectContent
          style={{
            background: 'rgba(255,255,255,0.85)',
            backdropFilter: 'blur(20px)',
            WebkitBackdropFilter: 'blur(20px)',
            border: '1px solid rgba(255,255,255,0.6)',
            borderRadius: '14px',
            boxShadow: '0 8px 32px rgba(0,0,0,0.08)',
            padding: '4px',
          }}
        >
          {names.length === 0 && <SelectItem value="__empty" disabled>暂无可用模型</SelectItem>}
          {names.map((n) => (
            <SelectItem
              key={n}
              value={n}
              style={{
                fontSize: '14px',
                fontWeight: 500,
                color: '#334155',
                borderRadius: '10px',
                padding: '8px 12px',
                cursor: 'pointer',
                transition: 'background 0.15s ease',
              }}
            >
              {n}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>

      {/* Status indicator */}
      <div className="flex items-center gap-2 text-[12px] text-slate-400/80">
        <div className="relative">
          <div className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
          <div className="absolute inset-0 w-1.5 h-1.5 rounded-full bg-emerald-400 animate-ping opacity-40" />
        </div>
        已连接
      </div>
    </header>
  );
}

// ------------------------------------------------------------------
// Layout — 根容器
// ------------------------------------------------------------------

export function Layout({
  activeModality, onModalityChange,
  models, selectedModel, onModelChange,
  children,
}: {
  activeModality: Modality;
  onModalityChange: (m: Modality) => void;
  models: Record<string, unknown>;
  selectedModel: string;
  onModelChange: (m: string) => void;
  children: ReactNode;
}) {
  return (
    <div className="h-screen w-screen flex overflow-hidden">
      <Sidebar active={activeModality} onSelect={onModalityChange} />
      <div className="flex-1 flex flex-col min-h-0 min-w-0 w-full">
        <Header models={models} selectedModel={selectedModel} onModelChange={onModelChange} />
        <main className="flex-1 flex flex-col min-h-0 w-full">
          {children}
        </main>
      </div>
    </div>
  );
}
