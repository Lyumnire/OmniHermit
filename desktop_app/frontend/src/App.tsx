/**
 * App — 根组件：加载模型 → 渲染 Layout → 切换模态视图。
 *
 * 管理：
 * - 模态切换
 * - 会话列表（按模态分组）
 * - 当前会话 ID
 * - 登录弹窗
 */

import { useState, useEffect, useCallback } from 'react';
import { ImageIcon, Video, Mic } from 'lucide-react';
import { Layout, type Modality, type SessionEntry } from './components/Layout';
import { ChatView } from './components/ChatView';
import { ImageGenView } from './components/ImageGenView';
import { VideoGenView } from './components/VideoGenView';
import { TtsView } from './components/TtsView';
import { AuthDialog } from './components/AuthDialog';
import { useModels } from './hooks/useModels';
import { useAuth } from './context/AuthContext';
import { api } from './lib/api_client';

const MODALITY_META: Record<Modality, { title: string; subtitle: string; icon: typeof ImageIcon }> = {
  llm: { title: '智能对话', subtitle: '与 AI 畅聊无限可能', icon: ImageIcon },
  image: { title: 'AI 绘图', subtitle: '输入描述，生成精美图像', icon: ImageIcon },
  video: { title: '视频生成', subtitle: '文字变视频，创意无限', icon: Video },
  tts: { title: '语音克隆', subtitle: '一句话复刻任何声音', icon: Mic },
};

function Placeholder({ modality }: { modality: Modality }) {
  const meta = MODALITY_META[modality];
  const Icon = meta.icon;

  return (
    <div className="flex-1 flex flex-col items-center justify-center min-h-0 animate-fade-in">
      <div className="flex flex-col items-center text-center">
        <div className="w-16 h-16 rounded-2xl bg-white/[0.3] backdrop-blur-xl border border-white/[0.4] flex items-center justify-center mb-5 shadow-lg shadow-black/[0.03]">
          <Icon size={24} className="text-slate-400/70" />
        </div>
        <h2 className="text-[20px] font-semibold text-slate-700 tracking-tight mb-1.5">
          {meta.title}
        </h2>
        <p className="text-[14px] text-slate-400/80 font-medium">
          {meta.subtitle}
        </p>
        <div className="mt-6 px-4 py-2 rounded-full bg-white/[0.35] backdrop-blur-lg border border-white/[0.45] text-[12px] text-slate-400/70 font-medium shadow-sm">
          即将上线
        </div>
      </div>
    </div>
  );
}

export default function App() {
  const { user, logout } = useAuth();
  const { models, loading } = useModels();
  const [modality, setModality] = useState<Modality>('llm');
  const [selectedModel, setSelectedModel] = useState('');

  // 会话状态
  const [sessions, setSessions] = useState<SessionEntry[]>([]);
  const [currentSessionId, setCurrentSessionId] = useState<number | null>(null);

  // 登录弹窗
  const [authDialogOpen, setAuthDialogOpen] = useState(false);

  const currentModels = models[modality] || {};
  const modelNames = Object.keys(currentModels);

  // --- 会话管理 ---

  /** 拉取当前模态的会话列表 */
  const fetchSessions = useCallback(async () => {
    if (!user) { setSessions([]); return; }
    try {
      const list = await api.getSessions(modality);
      setSessions(list);
    } catch {
      // 静默失败
    }
  }, [user, modality]);

  // 模态切换或登录状态变化时刷新会话列表
  useEffect(() => {
    fetchSessions();
  }, [fetchSessions]);

  /** 选择历史会话 */
  const handleSessionSelect = useCallback((id: number) => {
    setCurrentSessionId(id);
  }, []);

  /** 删除会话 */
  const handleSessionDelete = useCallback(async (id: number) => {
    try {
      await api.deleteSession(id);
      setSessions((prev) => prev.filter((s) => s.id !== id));
      if (currentSessionId === id) {
        setCurrentSessionId(null);
      }
    } catch {
      // 静默失败
    }
  }, [currentSessionId]);

  /** 新对话：重置 currentSessionId */
  const handleNewChat = useCallback(() => {
    setCurrentSessionId(null);
  }, []);

  /** 子组件创建新会话后的回调 */
  const handleSessionCreated = useCallback((newId: number) => {
    setCurrentSessionId(newId);
    fetchSessions();
  }, [fetchSessions]);

  // --- 模态切换 ---

  const handleModalityChange = (m: Modality) => {
    setModality(m);
    const names = Object.keys(models[m] || {});
    setSelectedModel(names[0] || '');
    setCurrentSessionId(null); // 切模态时重置会话
  };

  // 模型列表加载完成后自动选中第一个
  useEffect(() => {
    if (!loading && !selectedModel && modelNames.length > 0) {
      setSelectedModel(modelNames[0]);
    }
  }, [loading, selectedModel, modelNames]);

  const view = () => {
    switch (modality) {
      case 'llm':
        return (
          <ChatView
            model={selectedModel}
            models={models}
            currentSessionId={currentSessionId}
            onSessionCreated={handleSessionCreated}
          />
        );
      case 'image':
        return (
          <ImageGenView
            model={selectedModel}
            currentSessionId={currentSessionId}
            onSessionCreated={handleSessionCreated}
          />
        );
      case 'video':
        return (
          <VideoGenView
            model={selectedModel}
            currentSessionId={currentSessionId}
            onSessionCreated={handleSessionCreated}
          />
        );
      case 'tts':
        return (
          <TtsView
            model={selectedModel}
            currentSessionId={currentSessionId}
            onSessionCreated={handleSessionCreated}
          />
        );
      default:
        return <Placeholder modality={modality} />;
    }
  };

  return (
    <>
      <Layout
        activeModality={modality}
        onModalityChange={handleModalityChange}
        models={currentModels}
        selectedModel={selectedModel}
        onModelChange={setSelectedModel}
        sessions={sessions}
        currentSessionId={currentSessionId}
        onSessionSelect={handleSessionSelect}
        onSessionDelete={handleSessionDelete}
        onNewChat={handleNewChat}
        user={user}
        onLoginClick={() => setAuthDialogOpen(true)}
        onLogout={logout}
      >
        {view()}
      </Layout>
      <AuthDialog open={authDialogOpen} onOpenChange={setAuthDialogOpen} />
    </>
  );
}
