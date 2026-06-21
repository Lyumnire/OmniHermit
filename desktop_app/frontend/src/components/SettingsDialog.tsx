/**
 * SettingsDialog — 大厂级设置面板。
 *
 * 四页 Tabs：
 *   通用设置 — 语言、主题、清除缓存
 *   LLM 参数 — Temperature、Top P、Context Length
 *   绘图 / 视频 — Steps、CFG、分辨率、采样器
 *   模型管理 — 本地模型浏览、HuggingFace 下载、删除
 *
 * 修改时自动防抖保存（300ms）。
 */

import { useState, useEffect, useCallback, useRef } from 'react';
import {
  Monitor, Sun, Moon, Trash2, Loader2, Download, HardDrive, RefreshCw, FolderOpen,
} from 'lucide-react';
import {
  Dialog, DialogContent, DialogHeader, DialogTitle,
} from '@/components/ui/dialog';
import { useAuth } from '@/context/AuthContext';
import { api } from '@/lib/api_client';

// ------------------------------------------------------------------
// Types
// ------------------------------------------------------------------

interface SettingsDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

type TabKey = 'general' | 'llm' | 'image' | 'models';

interface AllSettings {
  // 通用
  theme: 'light' | 'dark' | 'system';
  language: 'zh' | 'en';
  // LLM
  llm_temperature: string;
  llm_top_p: string;
  llm_max_tokens: string;
  // Image / Video
  img_steps: string;
  img_cfg: string;
  img_width: string;
  img_height: string;
  img_sampler: string;
}

const DEFAULTS: AllSettings = {
  theme: 'light',
  language: 'zh',
  llm_temperature: '0.7',
  llm_top_p: '0.9',
  llm_max_tokens: '2048',
  img_steps: '30',
  img_cfg: '7.5',
  img_width: '512',
  img_height: '512',
  img_sampler: 'default',
};

const SAMPLERS = ['default', 'euler_a', 'euler', 'dpm++_2m', 'dpm++_sde', 'ddim', 'pndm', 'unipc'];
const RESOLUTIONS = ['512×512', '640×640', '768×768', '1024×1024', '1024×576', '576×1024'];

// ------------------------------------------------------------------
// Debounce hook
// ------------------------------------------------------------------

function useDebouncedCallback(fn: () => void, delay: number) {
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  const latestFn = useRef(fn);
  latestFn.current = fn;

  useEffect(() => {
    return () => { if (timer.current) clearTimeout(timer.current); };
  }, []);

  return useCallback(() => {
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(() => latestFn.current(), delay);
  }, [delay]);
}

// ------------------------------------------------------------------
// Slider 组件（复用 Liquid Crystal 风格）
// ------------------------------------------------------------------

function Slider({
  value, min, max, step, label, unit,
  onChange,
}: {
  value: number;
  min: number;
  max: number;
  step: number;
  label: string;
  unit?: string;
  onChange: (v: number) => void;
}) {
  const pct = ((value - min) / (max - min)) * 100;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <span style={{ fontSize: '13px', fontWeight: 500, color: '#475569' }}>{label}</span>
        <span style={{ fontSize: '13px', fontWeight: 600, color: '#1e293b', fontVariantNumeric: 'tabular-nums' }}>
          {value}{unit || ''}
        </span>
      </div>
      <div
        style={{ position: 'relative', height: '28px', display: 'flex', alignItems: 'center' }}
        onMouseDown={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const update = (clientX: number) => {
            const pct = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
            const raw = min + pct * (max - min);
            const snapped = Math.round(raw / step) * step;
            onChange(Math.max(min, Math.min(max, parseFloat(snapped.toFixed(2)))));
          };
          update(e.clientX);
          const onMove = (ev: MouseEvent) => update(ev.clientX);
          const onUp = () => { document.removeEventListener('mousemove', onMove); document.removeEventListener('mouseup', onUp); };
          document.addEventListener('mousemove', onMove);
          document.addEventListener('mouseup', onUp);
        }}
      >
        {/* Track */}
        <div style={{
          position: 'absolute', left: 0, right: 0, height: '4px', borderRadius: '2px',
          background: '#e2e8f0',
        }} />
        {/* Fill */}
        <div style={{
          position: 'absolute', left: 0, width: `${pct}%`, height: '4px', borderRadius: '2px',
          background: 'linear-gradient(90deg, #6366f1, #818cf8)',
        }} />
        {/* Thumb */}
        <div style={{
          position: 'absolute', left: `calc(${pct}% - 8px)`, width: '16px', height: '16px',
          borderRadius: '50%', background: '#fff', border: '2px solid #6366f1',
          boxShadow: '0 1px 4px rgba(0,0,0,0.12)', cursor: 'grab', zIndex: 1,
        }} />
      </div>
    </div>
  );
}

// ------------------------------------------------------------------
// Select 组件
// ------------------------------------------------------------------

function SettingSelect({
  value, options, label, onChange,
}: {
  value: string;
  options: { value: string; label: string }[];
  label: string;
  onChange: (v: string) => void;
}) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
      <span style={{ fontSize: '13px', fontWeight: 500, color: '#475569' }}>{label}</span>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        style={{
          height: '36px', padding: '0 12px', fontSize: '13px', fontWeight: 500,
          borderRadius: '10px', border: '1px solid rgba(148,163,184,0.25)',
          background: 'rgba(255,255,255,0.6)', color: '#1e293b', outline: 'none',
          cursor: 'pointer', appearance: 'none',
          backgroundImage: `url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%2394a3b8' stroke-width='2'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E")`,
          backgroundRepeat: 'no-repeat',
          backgroundPosition: 'right 12px center',
        }}
      >
        {options.map((o) => (
          <option key={o.value} value={o.value}>{o.label}</option>
        ))}
      </select>
    </div>
  );
}

// ------------------------------------------------------------------
// 主 Tab 页
// ------------------------------------------------------------------

function GeneralTab({ settings, onSettingChange }: { settings: AllSettings; onSettingChange: (k: keyof AllSettings, v: string) => void }) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
      {/* 主题 */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
        <span style={{ fontSize: '13px', fontWeight: 500, color: '#475569' }}>主题</span>
        <div style={{ display: 'flex', gap: '8px' }}>
          {([
            { key: 'light', label: '浅色', icon: Sun },
            { key: 'dark', label: '深色', icon: Moon },
            { key: 'system', label: '跟随系统', icon: Monitor },
          ] as const).map(({ key, label, icon: Icon }) => {
            const active = settings.theme === key;
            return (
              <button
                key={key}
                onClick={() => onSettingChange('theme', key)}
                style={{
                  flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '6px',
                  padding: '12px 8px', borderRadius: '12px', border: '1px solid',
                  borderColor: active ? 'rgba(99,102,241,0.3)' : 'rgba(148,163,184,0.2)',
                  background: active ? 'rgba(99,102,241,0.06)' : 'rgba(255,255,255,0.4)',
                  cursor: 'pointer', transition: 'all 0.15s',
                }}
              >
                <Icon size={18} style={{ color: active ? '#6366f1' : '#94a3b8' }} />
                <span style={{ fontSize: '12px', fontWeight: 500, color: active ? '#6366f1' : '#64748b' }}>{label}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* 语言 */}
      <SettingSelect
        label="界面语言"
        value={settings.language}
        options={[
          { value: 'zh', label: '中文' },
          { value: 'en', label: 'English' },
        ]}
        onChange={(v) => onSettingChange('language', v)}
      />

      {/* 清除缓存 */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
        <span style={{ fontSize: '13px', fontWeight: 500, color: '#475569' }}>数据管理</span>
        <button
          onClick={() => {
            if (confirm('确定要清除本地缓存吗？这将清除所有 localStorage 数据。')) {
              localStorage.clear();
              window.location.reload();
            }
          }}
          style={{
            display: 'flex', alignItems: 'center', gap: '8px',
            padding: '10px 14px', borderRadius: '10px', border: '1px solid rgba(239,68,68,0.2)',
            background: 'rgba(239,68,68,0.04)', color: '#ef4444',
            fontSize: '13px', fontWeight: 500, cursor: 'pointer', transition: 'all 0.15s',
          }}
          onMouseEnter={(e) => { e.currentTarget.style.background = 'rgba(239,68,68,0.1)'; }}
          onMouseLeave={(e) => { e.currentTarget.style.background = 'rgba(239,68,68,0.04)'; }}
        >
          <Trash2 size={15} />
          清除缓存
        </button>
      </div>
    </div>
  );
}

function LlmTab({ settings, onSettingChange }: { settings: AllSettings; onSettingChange: (k: keyof AllSettings, v: string) => void }) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
      <Slider
        label="Temperature"
        min={0} max={2} step={0.1}
        value={parseFloat(settings.llm_temperature)}
        onChange={(v) => onSettingChange('llm_temperature', String(v))}
      />
      <Slider
        label="Top P"
        min={0} max={1} step={0.05}
        value={parseFloat(settings.llm_top_p)}
        onChange={(v) => onSettingChange('llm_top_p', String(v))}
      />
      <SettingSelect
        label="Context Length"
        value={settings.llm_max_tokens}
        options={[
          { value: '1024', label: '1024 tokens' },
          { value: '2048', label: '2048 tokens' },
          { value: '4096', label: '4096 tokens' },
          { value: '8192', label: '8192 tokens' },
        ]}
        onChange={(v) => onSettingChange('llm_max_tokens', v)}
      />
    </div>
  );
}

function ImageTab({ settings, onSettingChange }: { settings: AllSettings; onSettingChange: (k: keyof AllSettings, v: string) => void }) {
  const resIdx = RESOLUTIONS.indexOf(`${settings.img_width}×${settings.img_height}`);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
      <Slider
        label="Inference Steps"
        min={1} max={100} step={1}
        value={parseInt(settings.img_steps)}
        onChange={(v) => onSettingChange('img_steps', String(v))}
      />
      <Slider
        label="CFG Scale"
        min={1} max={30} step={0.5}
        value={parseFloat(settings.img_cfg)}
        onChange={(v) => onSettingChange('img_cfg', String(v))}
      />
      <SettingSelect
        label="输出分辨率"
        value={resIdx >= 0 ? RESOLUTIONS[resIdx] : `${settings.img_width}×${settings.img_height}`}
        options={RESOLUTIONS.map((r) => ({ value: r, label: r }))}
        onChange={(v) => {
          const [w, h] = v.split('×');
          onSettingChange('img_width', w);
          onSettingChange('img_height', h);
        }}
      />
      <SettingSelect
        label="采样方法"
        value={settings.img_sampler}
        options={SAMPLERS.map((s) => ({ value: s, label: s }))}
        onChange={(v) => onSettingChange('img_sampler', v)}
      />
    </div>
  );
}

// ------------------------------------------------------------------
// 模型管理 Tab
// ------------------------------------------------------------------

interface LocalModel {
  name: string;
  path: string;
  format: string;
}

interface DownloadTaskInfo {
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
}

const FORMAT_COLORS: Record<string, string> = {
  gguf: '#8b5cf6',
  safetensors: '#f59e0b',
  dir: '#6366f1',
  pt: '#ef4444',
};

function ModelsTab() {
  const { user } = useAuth();
  const [localModels, setLocalModels] = useState<Record<string, LocalModel[]>>({});
  const [loadingModels, setLoadingModels] = useState(true);

  // 下载表单
  const [repoId, setRepoId] = useState('');
  const [filename, setFilename] = useState('');
  const [downloadModality, setDownloadModality] = useState('llm');
  const [downloading, setDownloading] = useState(false);

  // 下载进度
  const [tasks, setTasks] = useState<DownloadTaskInfo[]>([]);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // 加载本地模型
  const fetchModels = useCallback(async () => {
    setLoadingModels(true);
    try {
      const data = await api.getLocalModels();
      setLocalModels(data.models);
    } catch {}
    setLoadingModels(false);
  }, []);

  useEffect(() => {
    if (user) fetchModels();
  }, [user, fetchModels]);

  // 轮询下载进度
  useEffect(() => {
    const hasActive = tasks.some((t) => t.status === 'pending' || t.status === 'downloading');
    if (hasActive && !pollRef.current) {
      pollRef.current = setInterval(async () => {
        try {
          const data = await api.getDownloadProgress();
          setTasks(data.tasks);
          // 如果没有活跃任务了，停止轮询
          const stillActive = data.tasks.some((t) => t.status === 'pending' || t.status === 'downloading');
          if (!stillActive && pollRef.current) {
            clearInterval(pollRef.current);
            pollRef.current = null;
            // 刷新本地模型列表
            fetchModels();
          }
        } catch {}
      }, 1500);
    } else if (!hasActive && pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }

    return () => {
      if (pollRef.current) {
        clearInterval(pollRef.current);
        pollRef.current = null;
      }
    };
  }, [tasks, fetchModels]);

  // 启动下载
  const handleDownload = useCallback(async () => {
    if (!repoId.trim()) return;
    setDownloading(true);
    try {
      const result = await api.downloadModel(repoId.trim(), downloadModality, filename.trim() || undefined);
      // 初始化本地任务状态
      setTasks((prev) => [...prev, {
        task_id: result.task_id,
        repo_id: repoId.trim(),
        filename: filename.trim() || null,
        modality: downloadModality,
        status: 'pending',
        progress: 0,
        speed: 0,
        total_size: 0,
        downloaded: 0,
        target_dir: '',
        error: '',
      }]);
      setRepoId('');
      setFilename('');
    } catch {}
    setDownloading(false);
  }, [repoId, filename, downloadModality]);

  // 删除模型
  const handleDelete = useCallback(async (model: LocalModel) => {
    if (!confirm(`确定要删除模型 "${model.name}" 吗？\n路径: ${model.path}`)) return;
    try {
      await api.deleteModel(model.path);
      fetchModels();
    } catch {}
  }, [fetchModels]);

  const activeTasks = tasks.filter((t) => t.status === 'pending' || t.status === 'downloading');

  const MODALITY_LABELS: Record<string, string> = { llm: 'LLM', image: 'Image', video: 'Video', tts: 'TTS' };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
      {/* 下载进行中 */}
      {activeTasks.length > 0 && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Download size={15} style={{ color: '#6366f1' }} />
            <span style={{ fontSize: '13px', fontWeight: 600, color: '#1e293b' }}>正在下载</span>
          </div>
          {activeTasks.map((t) => (
            <div key={t.task_id} style={{
              padding: '14px 16px', borderRadius: '12px',
              background: 'rgba(99,102,241,0.04)', border: '1px solid rgba(99,102,241,0.12)',
            }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px' }}>
                <span style={{ fontSize: '13px', fontWeight: 500, color: '#1e293b', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', maxWidth: '70%' }}>
                  {t.repo_id}
                </span>
                <span style={{ fontSize: '12px', color: '#6366f1', fontWeight: 600, fontVariantNumeric: 'tabular-nums' }}>
                  {t.progress.toFixed(1)}%
                </span>
              </div>
              {/* Progress bar */}
              <div style={{ height: '4px', borderRadius: '2px', background: '#e2e8f0', overflow: 'hidden', marginBottom: '6px' }}>
                <div style={{
                  height: '100%', borderRadius: '2px',
                  background: 'linear-gradient(90deg, #6366f1, #818cf8)',
                  width: `${t.progress}%`, transition: 'width 0.3s ease',
                }} />
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', color: '#94a3b8' }}>
                <span>{MODALITY_LABELS[t.modality] || t.modality}</span>
                <span style={{ fontVariantNumeric: 'tabular-nums' }}>
                  {t.speed > 0 ? `${t.speed.toFixed(1)} MB/s` : '计算中...'}
                </span>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* 下载新模型 */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <Download size={15} style={{ color: '#475569' }} />
          <span style={{ fontSize: '13px', fontWeight: 600, color: '#1e293b' }}>下载新模型</span>
        </div>

        {/* Repo ID */}
        <input
          value={repoId}
          onChange={(e) => setRepoId(e.target.value)}
          placeholder="HuggingFace Repo ID（如 Qwen/Qwen3-0.6B）"
          style={{
            height: '38px', padding: '0 14px', fontSize: '13px',
            borderRadius: '10px', border: '1px solid rgba(148,163,184,0.25)',
            background: 'rgba(255,255,255,0.6)', outline: 'none', color: '#1e293b',
            fontFeatureSettings: '"tnum"',
          }}
        />

        {/* Filename (optional) */}
        <input
          value={filename}
          onChange={(e) => setFilename(e.target.value)}
          placeholder="文件名（可选，GGUF 单文件如 qwen3-0.6b.gguf）"
          style={{
            height: '38px', padding: '0 14px', fontSize: '13px',
            borderRadius: '10px', border: '1px solid rgba(148,163,184,0.25)',
            background: 'rgba(255,255,255,0.6)', outline: 'none', color: '#1e293b',
          }}
        />

        {/* Modality + Download button */}
        <div style={{ display: 'flex', gap: '8px' }}>
          <select
            value={downloadModality}
            onChange={(e) => setDownloadModality(e.target.value)}
            style={{
              height: '38px', padding: '0 12px', fontSize: '13px', fontWeight: 500,
              borderRadius: '10px', border: '1px solid rgba(148,163,184,0.25)',
              background: 'rgba(255,255,255,0.6)', color: '#1e293b', outline: 'none',
              cursor: 'pointer', flex: 1,
            }}
          >
            <option value="llm">LLM</option>
            <option value="image">Image</option>
            <option value="video">Video</option>
            <option value="tts">TTS</option>
          </select>
          <button
            onClick={handleDownload}
            disabled={!repoId.trim() || downloading}
            style={{
              height: '38px', padding: '0 20px', borderRadius: '10px', border: 'none',
              background: repoId.trim() && !downloading ? '#1e293b' : '#94a3b8',
              color: '#fff', fontSize: '13px', fontWeight: 500, cursor: repoId.trim() && !downloading ? 'pointer' : 'not-allowed',
              display: 'flex', alignItems: 'center', gap: '6px', transition: 'background 0.15s',
            }}
          >
            {downloading ? <Loader2 size={14} className="animate-spin" /> : <Download size={14} />}
            下载
          </button>
        </div>
      </div>

      {/* 本地模型列表 */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <HardDrive size={15} style={{ color: '#475569' }} />
            <span style={{ fontSize: '13px', fontWeight: 600, color: '#1e293b' }}>本地模型</span>
          </div>
          <button
            onClick={fetchModels}
            style={{
              display: 'flex', alignItems: 'center', gap: '4px',
              padding: '4px 10px', borderRadius: '8px', border: 'none',
              background: 'transparent', color: '#94a3b8', fontSize: '12px',
              cursor: 'pointer', transition: 'all 0.15s',
            }}
            onMouseEnter={(e) => { e.currentTarget.style.background = 'rgba(255,255,255,0.4)'; e.currentTarget.style.color = '#475569'; }}
            onMouseLeave={(e) => { e.currentTarget.style.background = 'transparent'; e.currentTarget.style.color = '#94a3b8'; }}
          >
            <RefreshCw size={12} />
            刷新
          </button>
        </div>

        {loadingModels ? (
          <div style={{ display: 'flex', justifyContent: 'center', padding: '24px' }}>
            <Loader2 size={18} className="animate-spin" style={{ color: '#94a3b8' }} />
          </div>
        ) : Object.values(localModels).every((m) => m.length === 0) ? (
          <div style={{ fontSize: '13px', color: '#94a3b8', textAlign: 'center', padding: '24px' }}>
            暂无本地模型
          </div>
        ) : (
          Object.entries(localModels).map(([modality, models]) => (
            models.length > 0 && (
              <div key={modality} style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                <span style={{ fontSize: '11px', fontWeight: 600, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.1em' }}>
                  {MODALITY_LABELS[modality] || modality}
                </span>
                {models.map((m) => (
                  <div
                    key={m.path}
                    style={{
                      display: 'flex', alignItems: 'center', justifyContent: 'space-between',
                      padding: '10px 14px', borderRadius: '10px',
                      background: 'rgba(255,255,255,0.3)', border: '1px solid rgba(148,163,184,0.1)',
                      transition: 'all 0.15s',
                    }}
                    onMouseEnter={(e) => { e.currentTarget.style.background = 'rgba(255,255,255,0.5)'; }}
                    onMouseLeave={(e) => { e.currentTarget.style.background = 'rgba(255,255,255,0.3)'; }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: '10px', minWidth: 0, flex: 1 }}>
                      <FolderOpen size={14} style={{ color: '#94a3b8', flexShrink: 0 }} />
                      <div style={{ minWidth: 0, flex: 1 }}>
                        <div style={{ fontSize: '13px', fontWeight: 500, color: '#1e293b', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                          {m.name}
                        </div>
                        <div style={{ fontSize: '11px', color: '#94a3b8', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                          {m.path}
                        </div>
                      </div>
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexShrink: 0 }}>
                      <span style={{
                        fontSize: '10px', fontWeight: 600, padding: '2px 8px', borderRadius: '6px',
                        background: (FORMAT_COLORS[m.format] || '#94a3b8') + '18',
                        color: FORMAT_COLORS[m.format] || '#94a3b8',
                        textTransform: 'uppercase',
                      }}>
                        {m.format}
                      </span>
                      <button
                        onClick={() => handleDelete(m)}
                        style={{
                          display: 'flex', alignItems: 'center', justifyContent: 'center',
                          width: '28px', height: '28px', borderRadius: '8px',
                          border: 'none', background: 'transparent', cursor: 'pointer',
                          color: '#94a3b8', transition: 'all 0.15s',
                        }}
                        onMouseEnter={(e) => { e.currentTarget.style.background = 'rgba(239,68,68,0.1)'; e.currentTarget.style.color = '#ef4444'; }}
                        onMouseLeave={(e) => { e.currentTarget.style.background = 'transparent'; e.currentTarget.style.color = '#94a3b8'; }}
                        title="删除模型"
                      >
                        <Trash2 size={14} />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )
          ))
        )}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------
// 主组件
// ------------------------------------------------------------------

const TABS: { key: TabKey; label: string }[] = [
  { key: 'general', label: '通用设置' },
  { key: 'llm', label: 'LLM 参数' },
  { key: 'image', label: '绘图 / 视频' },
  { key: 'models', label: '模型管理' },
];

/** 应用主题到 <html> 元素 */
function applyTheme(theme: 'light' | 'dark' | 'system') {
  const root = document.documentElement;
  if (theme === 'dark') {
    root.classList.add('dark');
  } else if (theme === 'light') {
    root.classList.remove('dark');
  } else {
    // system
    const prefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
    root.classList.toggle('dark', prefersDark);
  }
}

export function SettingsDialog({ open, onOpenChange }: SettingsDialogProps) {
  const { user } = useAuth();
  const [activeTab, setActiveTab] = useState<TabKey>('general');
  const [settings, setSettings] = useState<AllSettings>(DEFAULTS);
  const [loading, setLoading] = useState(false);
  const [saved, setSaved] = useState(false);
  const mountedRef = useRef(false);

  // 加载配置
  useEffect(() => {
    if (!open || !user) return;
    setLoading(true);
    api.getUserConfig().then(({ config }) => {
      setSettings((prev) => {
        const merged = { ...prev };
        for (const [k, v] of Object.entries(config)) {
          if (k in merged) (merged as any)[k] = v;
        }
        return merged;
      });
      setLoading(false);
    }).catch(() => setLoading(false));
  }, [open, user]);

  // 首次加载时应用主题
  useEffect(() => {
    if (mountedRef.current) return;
    mountedRef.current = true;
    const saved = localStorage.getItem('omnihermit_config');
    if (saved) {
      try {
        const cfg = JSON.parse(saved);
        if (cfg.theme) applyTheme(cfg.theme);
      } catch {}
    }
  }, []);

  // 防抖保存
  const debouncedSave = useDebouncedCallback(() => {
    if (!user) return;
    const toSave: Record<string, string> = {};
    for (const [k, v] of Object.entries(settings)) {
      toSave[k] = v;
    }
    api.saveUserConfig(toSave).catch(() => {});
    // 本地缓存主题
    localStorage.setItem('omnihermit_config', JSON.stringify({ theme: settings.theme }));
    applyTheme(settings.theme as any);
    setSaved(true);
    setTimeout(() => setSaved(false), 1500);
  }, 300);

  const handleSettingChange = useCallback((key: keyof AllSettings, value: string) => {
    setSettings((prev) => ({ ...prev, [key]: value }));
    debouncedSave();
  }, [debouncedSave]);

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent
        style={{
          background: 'rgba(255,255,255,0.82)',
          backdropFilter: 'blur(24px)',
          WebkitBackdropFilter: 'blur(24px)',
          border: '1px solid rgba(255,255,255,0.6)',
          borderRadius: '20px',
          boxShadow: '0 16px 64px rgba(0,0,0,0.1)',
          padding: '0',
          maxWidth: '480px',
          maxHeight: '80vh',
          overflow: 'hidden',
        }}
        showCloseButton
      >
        <DialogHeader
          style={{ padding: '24px 24px 0' }}
        >
          <DialogTitle
            style={{
              fontSize: '18px',
              fontWeight: 600,
              color: '#1e293b',
              letterSpacing: '-0.01em',
            }}
          >
            设置
          </DialogTitle>
        </DialogHeader>

        {/* Tabs */}
        <div style={{
          display: 'flex', gap: '2px', padding: '16px 24px 0',
          borderBottom: '1px solid rgba(148,163,184,0.15)',
        }}>
          {TABS.map((tab) => (
            <button
              key={tab.key}
              onClick={() => setActiveTab(tab.key)}
              style={{
                padding: '8px 16px', borderRadius: '8px 8px 0 0',
                border: 'none', cursor: 'pointer', fontSize: '13px', fontWeight: 500,
                background: activeTab === tab.key ? 'rgba(99,102,241,0.06)' : 'transparent',
                color: activeTab === tab.key ? '#6366f1' : '#94a3b8',
                transition: 'all 0.15s',
                borderBottom: activeTab === tab.key ? '2px solid #6366f1' : '2px solid transparent',
              }}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {/* Content */}
        <div style={{ padding: '20px 24px 24px', overflowY: 'auto', maxHeight: 'calc(80vh - 120px)' }}>
          {loading ? (
            <div style={{ display: 'flex', justifyContent: 'center', padding: '40px' }}>
              <Loader2 size={20} className="animate-spin" style={{ color: '#94a3b8' }} />
            </div>
          ) : (
            <>
              {activeTab === 'general' && <GeneralTab settings={settings} onSettingChange={handleSettingChange} />}
              {activeTab === 'llm' && <LlmTab settings={settings} onSettingChange={handleSettingChange} />}
              {activeTab === 'image' && <ImageTab settings={settings} onSettingChange={handleSettingChange} />}
              {activeTab === 'models' && <ModelsTab />}
            </>
          )}
        </div>

        {/* Save indicator */}
        {saved && (
          <div style={{
            position: 'absolute', bottom: '16px', right: '24px',
            fontSize: '12px', color: '#22c55e', fontWeight: 500,
            display: 'flex', alignItems: 'center', gap: '4px',
          }}>
            ✓ 已保存
          </div>
        )}
      </DialogContent>
    </Dialog>
  );
}
