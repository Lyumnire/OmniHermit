/**
 * App — 根组件：加载模型 → 渲染 Layout → 切换模态视图。
 */

import { useState, useEffect } from 'react';
import { ImageIcon, Video, Mic } from 'lucide-react';
import { Layout, type Modality } from './components/Layout';
import { ChatView } from './components/ChatView';
import { ImageGenView } from './components/ImageGenView';
import { VideoGenView } from './components/VideoGenView';
import { TtsView } from './components/TtsView';
import { useModels } from './hooks/useModels';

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
  const { models, loading } = useModels();
  const [modality, setModality] = useState<Modality>('llm');
  const [selectedModel, setSelectedModel] = useState('');

  const currentModels = models[modality] || {};
  const modelNames = Object.keys(currentModels);

  const handleModalityChange = (m: Modality) => {
    setModality(m);
    const names = Object.keys(models[m] || {});
    setSelectedModel(names[0] || '');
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
        return <ChatView model={selectedModel} models={models} />;
      case 'image':
        return <ImageGenView model={selectedModel} />;
      case 'video':
        return <VideoGenView model={selectedModel} />;
      case 'tts':
        return <TtsView model={selectedModel} />;
      default:
        return <Placeholder modality={modality} />;
    }
  };

  return (
    <Layout
      activeModality={modality}
      onModalityChange={handleModalityChange}
      models={currentModels}
      selectedModel={selectedModel}
      onModelChange={setSelectedModel}
    >
      {view()}
    </Layout>
  );
}
