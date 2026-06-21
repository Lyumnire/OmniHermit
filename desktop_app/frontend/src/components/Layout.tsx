/**
 * Layout — Liquid Crystal 液态玻璃布局。
 *
 * 结构：
 * ┌─ Sidebar ─┬─ Header ─────────────────┐
 * │  Brand     │                           │
 * │  Nav       │  [Model selector] [Avatar]│
 * │  History   ├─ Main (flex-1) ──────────┤
 * │  Footer    │  (children)               │
 * └────────────┴───────────────────────────┘
 */

import { useState, useRef, useEffect, type ReactNode } from 'react';
import {
  MessageSquare, ImageIcon, Video, Mic, Settings,
  Plus, Trash2, LogOut, User as UserIcon,
} from 'lucide-react';
import {
  Select, SelectContent, SelectItem, SelectTrigger, SelectValue,
} from '@/components/ui/select';
import { Avatar, AvatarFallback } from '@/components/ui/avatar';
import { SettingsDialog } from '@/components/SettingsDialog';

export type Modality = 'llm' | 'image' | 'video' | 'tts';

const NAV: { key: Modality; label: string; icon: typeof MessageSquare }[] = [
  { key: 'llm', label: '智能对话', icon: MessageSquare },
  { key: 'image', label: 'AI 绘图', icon: ImageIcon },
  { key: 'video', label: '视频生成', icon: Video },
  { key: 'tts', label: '语音克隆', icon: Mic },
];

/** 会话条目 */
export interface SessionEntry {
  id: number;
  title: string;
  modality: string;
  model_name: string | null;
  created_at: string;
}

// ------------------------------------------------------------------
// Sidebar — 磨砂玻璃，统一内边距 + 呼吸感
// ------------------------------------------------------------------

function Sidebar({
  active, onSelect,
  sessions, currentSessionId, onSessionSelect, onSessionDelete, onNewChat,
  onSettingsOpen,
}: {
  active: Modality;
  onSelect: (m: Modality) => void;
  sessions: SessionEntry[];
  currentSessionId: number | null;
  onSessionSelect: (id: number) => void;
  onSessionDelete: (id: number) => void;
  onNewChat: () => void;
  onSettingsOpen: () => void;
}) {
  const [hoveredId, setHoveredId] = useState<number | null>(null);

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
      <nav style={{ display: 'flex', flexDirection: 'column', gap: '2px', padding: '4px 0', flexShrink: 0 }}>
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

      {/* Session history */}
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', minHeight: 0, overflow: 'hidden' }}>
        <div style={{ fontSize: '11px', fontWeight: 600, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.12em', padding: '4px 12px 8px', flexShrink: 0 }}>
          历史
        </div>
        <div style={{ flex: 1, overflowY: 'auto', padding: '0 4px' }}>
          {sessions.length === 0 && (
            <div style={{ fontSize: '12px', color: '#cbd5e1', padding: '8px 12px', textAlign: 'center' }}>
              暂无会话
            </div>
          )}
          {sessions.map((s) => {
            const isCurrent = s.id === currentSessionId;
            const isHovered = hoveredId === s.id;
            return (
              <div
                key={s.id}
                onClick={() => onSessionSelect(s.id)}
                onMouseEnter={() => setHoveredId(s.id)}
                onMouseLeave={() => setHoveredId(null)}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  padding: '8px 12px',
                  borderRadius: '10px',
                  cursor: 'pointer',
                  transition: 'all 0.15s ease',
                  background: isCurrent ? 'rgba(15,23,42,0.06)' : 'transparent',
                  marginBottom: '2px',
                }}
              >
                <span
                  style={{
                    fontSize: '13px',
                    fontWeight: isCurrent ? 500 : 400,
                    color: isCurrent ? '#1e293b' : '#64748b',
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                    whiteSpace: 'nowrap',
                    flex: 1,
                    minWidth: 0,
                  }}
                >
                  {s.title || '新对话'}
                </span>
                {isHovered && (
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      onSessionDelete(s.id);
                    }}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      width: '24px',
                      height: '24px',
                      borderRadius: '6px',
                      border: 'none',
                      background: 'transparent',
                      cursor: 'pointer',
                      color: '#94a3b8',
                      flexShrink: 0,
                      transition: 'all 0.15s',
                    }}
                    onMouseEnter={(e) => {
                      e.currentTarget.style.background = 'rgba(239,68,68,0.1)';
                      e.currentTarget.style.color = '#ef4444';
                    }}
                    onMouseLeave={(e) => {
                      e.currentTarget.style.background = 'transparent';
                      e.currentTarget.style.color = '#94a3b8';
                    }}
                  >
                    <Trash2 size={14} />
                  </button>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Divider */}
      <div style={{ height: '1px', margin: '8px 10px', background: 'linear-gradient(to right, transparent, rgba(148,163,184,0.25), transparent)' }} />

      {/* Footer */}
      <div style={{ padding: '4px 0', flexShrink: 0, display: 'flex', flexDirection: 'column', gap: '2px' }}>
        {/* New chat */}
        <button
          onClick={onNewChat}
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
            color: '#64748b',
            transition: 'all 0.15s ease',
          }}
          onMouseEnter={(e) => {
            e.currentTarget.style.background = 'rgba(255,255,255,0.4)';
          }}
          onMouseLeave={(e) => {
            e.currentTarget.style.background = 'transparent';
          }}
        >
          <Plus size={16} style={{ flexShrink: 0 }} />
          新对话
        </button>
        {/* Settings */}
        <button
          onClick={onSettingsOpen}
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
  user, onLoginClick, onLogout,
}: {
  models: Record<string, unknown>;
  selectedModel: string;
  onModelChange: (m: string) => void;
  user: { id: number; username: string } | null;
  onLoginClick: () => void;
  onLogout: () => void;
}) {
  const names = Object.keys(models);
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);

  // 点击外部关闭菜单
  useEffect(() => {
    if (!menuOpen) return;
    const handler = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    document.addEventListener('mousedown', handler);
    return () => document.removeEventListener('mousedown', handler);
  }, [menuOpen]);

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
      {/* Model selector */}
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

      {/* Right side: status + user */}
      <div className="flex items-center gap-4">
        {/* Status indicator */}
        <div className="flex items-center gap-2 text-[12px] text-slate-400/80">
          <div className="relative">
            <div className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
            <div className="absolute inset-0 w-1.5 h-1.5 rounded-full bg-emerald-400 animate-ping opacity-40" />
          </div>
          已连接
        </div>

        {/* User avatar / Login button */}
        {user ? (
          <div ref={menuRef} style={{ position: 'relative' }}>
            <button
              onClick={() => setMenuOpen(!menuOpen)}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '8px',
                padding: '4px 8px 4px 4px',
                borderRadius: '12px',
                border: 'none',
                background: menuOpen ? 'rgba(255,255,255,0.5)' : 'transparent',
                cursor: 'pointer',
                transition: 'background 0.15s',
              }}
              onMouseEnter={(e) => { if (!menuOpen) e.currentTarget.style.background = 'rgba(255,255,255,0.4)'; }}
              onMouseLeave={(e) => { if (!menuOpen) e.currentTarget.style.background = 'transparent'; }}
            >
              <Avatar size="sm">
                <AvatarFallback style={{
                  fontSize: '12px',
                  fontWeight: 600,
                  background: 'rgba(99,102,241,0.1)',
                  color: '#6366f1',
                }}>
                  {user.username.charAt(0).toUpperCase()}
                </AvatarFallback>
              </Avatar>
              <span style={{ fontSize: '13px', fontWeight: 500, color: '#475569' }}>
                {user.username}
              </span>
            </button>

            {/* Dropdown menu */}
            {menuOpen && (
              <div style={{
                position: 'absolute',
                top: 'calc(100% + 8px)',
                right: 0,
                minWidth: '160px',
                background: 'rgba(255,255,255,0.85)',
                backdropFilter: 'blur(20px)',
                WebkitBackdropFilter: 'blur(20px)',
                border: '1px solid rgba(255,255,255,0.6)',
                borderRadius: '14px',
                boxShadow: '0 8px 32px rgba(0,0,0,0.1)',
                padding: '6px',
                zIndex: 50,
              }}>
                <button
                  onClick={() => { setMenuOpen(false); onLogout(); }}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '8px',
                    width: '100%',
                    padding: '8px 12px',
                    fontSize: '13px',
                    fontWeight: 500,
                    color: '#ef4444',
                    borderRadius: '10px',
                    border: 'none',
                    background: 'transparent',
                    cursor: 'pointer',
                    transition: 'background 0.15s',
                  }}
                  onMouseEnter={(e) => { e.currentTarget.style.background = 'rgba(239,68,68,0.08)'; }}
                  onMouseLeave={(e) => { e.currentTarget.style.background = 'transparent'; }}
                >
                  <LogOut size={14} />
                  退出登录
                </button>
              </div>
            )}
          </div>
        ) : (
          <button
            onClick={onLoginClick}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              padding: '6px 14px',
              fontSize: '13px',
              fontWeight: 500,
              color: '#6366f1',
              borderRadius: '10px',
              border: '1px solid rgba(99,102,241,0.2)',
              background: 'rgba(99,102,241,0.06)',
              cursor: 'pointer',
              transition: 'all 0.15s',
            }}
            onMouseEnter={(e) => {
              e.currentTarget.style.background = 'rgba(99,102,241,0.12)';
              e.currentTarget.style.borderColor = 'rgba(99,102,241,0.3)';
            }}
            onMouseLeave={(e) => {
              e.currentTarget.style.background = 'rgba(99,102,241,0.06)';
              e.currentTarget.style.borderColor = 'rgba(99,102,241,0.2)';
            }}
          >
            <UserIcon size={14} />
            登录
          </button>
        )}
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
  sessions, currentSessionId, onSessionSelect, onSessionDelete, onNewChat,
  user, onLoginClick, onLogout,
  children,
}: {
  activeModality: Modality;
  onModalityChange: (m: Modality) => void;
  models: Record<string, unknown>;
  selectedModel: string;
  onModelChange: (m: string) => void;
  sessions: SessionEntry[];
  currentSessionId: number | null;
  onSessionSelect: (id: number) => void;
  onSessionDelete: (id: number) => void;
  onNewChat: () => void;
  user: { id: number; username: string } | null;
  onLoginClick: () => void;
  onLogout: () => void;
  children: ReactNode;
}) {
  const [settingsOpen, setSettingsOpen] = useState(false);

  return (
    <div className="h-screen w-screen flex overflow-hidden">
      <Sidebar
        active={activeModality}
        onSelect={onModalityChange}
        sessions={sessions}
        currentSessionId={currentSessionId}
        onSessionSelect={onSessionSelect}
        onSessionDelete={onSessionDelete}
        onNewChat={onNewChat}
        onSettingsOpen={() => setSettingsOpen(true)}
      />
      <div className="flex-1 flex flex-col min-h-0 min-w-0 w-full">
        <Header
          models={models}
          selectedModel={selectedModel}
          onModelChange={onModelChange}
          user={user}
          onLoginClick={onLoginClick}
          onLogout={onLogout}
        />
        <main className="flex-1 flex flex-col min-h-0 w-full">
          {children}
        </main>
      </div>
      <SettingsDialog open={settingsOpen} onOpenChange={setSettingsOpen} />
    </div>
  );
}
