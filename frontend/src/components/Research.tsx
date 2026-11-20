import { lazy, Suspense, useEffect, useId, useRef, useState, type FormEvent } from 'react';
import { ArrowRight, Check, ChevronDown, CodeXml, Download, FileText, Info, Lightbulb, Layers3, LoaderCircle, MessageSquare, Paperclip, Search, SlidersHorizontal, Square, Upload, X } from 'lucide-react';
import { api, errorMessage, post } from '../api';
import { useRun } from '../hooks/useRun';
import Trace, { QuestionCard } from './Trace';
import type { Artifact, Conversation, Document, Run, Skill } from '../types';

const runStatuses: Record<string, string> = {
  queued: '排队中', running: '运行中', waiting: '等待回复',
  completed: '已完成', failed: '失败', cancelled: '已停止',
};
const builtinPresentation = {
  drawio: { label: '图表绘制', description: '生成可编辑的科研流程图', tone: 'lilac', Icon: Layers3 },
  'literature-review': { label: '文献综述', description: '检索与梳理相关研究', tone: 'sky', Icon: Search },
  'scientific-critical-thinking': { label: '科学批判性思考', description: '评估研究结论和证据', tone: 'apricot', Icon: Lightbulb },
};
const Markdown = lazy(() => import('./Markdown'));
const examples = [
  { Icon: Search, tone: 'sky', title: '多角度文献检索', description: '从多个来源查找文献，核对发表信息。', prompt: '请检索近三年关于大语言模型推理加速的论文，重点关注投机解码与 KV 缓存优化。从多个来源核查发表信息，并比较各方法的延迟、吞吐量和显存开销，注明实验条件。' },
  { Icon: FileText, tone: 'mint', title: '深入理解一篇论文', description: '读懂论文的方法、实验与评测指标。', prompt: '请深入解读我上传的论文：它解决什么问题？核心方法是什么？使用了哪些数据集、评测指标和消融实验？请给出页码依据。' },
  { Icon: Lightbulb, tone: 'apricot', title: '探索研究创新点', description: '梳理研究空白，提出可验证的假设。', prompt: '请梳理近年大语言模型在有限显存下进行长上下文推理的方法，找出仍待解决的问题，并提出可验证的优化假设、对照实验和评估指标。' },
  { Icon: CodeXml, tone: 'lilac', title: '推导、编程与可视化', description: '推导公式、编写代码并绘制流程图。', prompt: '请解释对比学习 InfoNCE 损失的推导过程，给出清晰的 PyTorch 实现，并生成一个 SVG 流程图。' },
];

export function ArtifactList({ artifacts }: { artifacts: Artifact[] }) {
  if (!artifacts.length) return null;
  return <section className="artifacts"><h3>研究产物 <small>{artifacts.length}</small></h3>{artifacts.map(item => <details className="artifact" key={item.id}>
    <summary><FileText size={16} />{item.name}</summary>
    {item.preview_url && <><iframe title={item.name} src={item.preview_url} loading="lazy" sandbox="allow-scripts allow-same-origin allow-downloads allow-popups" style={{width:'100%',height:260,border:0}} /><a className="text-button" href={item.preview_url} target="_blank" rel="noreferrer">在 draw.io 查看、编辑和导出 SVG</a></>}
    {item.media_type === 'image/svg+xml' && <><img src={`/api/artifacts/${item.id}`} alt={item.name} loading="lazy" /><a className="text-button" href={`/api/artifacts/${item.id}`} target="_blank" rel="noreferrer">放大查看</a></>}
    <a className="text-button" href={`/api/artifacts/${item.id}?download=true`} download><Download size={16} />下载文件</a>
  </details>)}</section>;
}

function SkillPicker({ skills, selected, onToggle }: {
  skills: Skill[];
  selected: string[];
  onToggle: (id: string) => void;
}) {
  const id = useId();
  const trigger = useRef<HTMLButtonElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    if (!open) return;
    function positionPanel() {
      if (!trigger.current || !panel.current) return;
      const rect = trigger.current.getBoundingClientRect();
      const viewport = window.visualViewport;
      const leftEdge = viewport?.offsetLeft ?? 0;
      const topEdge = viewport?.offsetTop ?? 0;
      const rightEdge = leftEdge + (viewport?.width ?? window.innerWidth);
      const bottomEdge = topEdge + (viewport?.height ?? window.innerHeight);
      const gap = 8;
      const above = rect.top - topEdge - 2 * gap;
      const below = bottomEdge - rect.bottom - 2 * gap;
      const width = Math.min(320, rightEdge - leftEdge - 2 * gap);
      const left = Math.max(leftEdge + gap, Math.min(rect.left, rightEdge - width - gap));
      const style = panel.current.style;
      style.width = `${width}px`;
      const preferredHeight = Math.min(360, panel.current.scrollHeight + 2);
      const upwards = below < preferredHeight && above > below;
      const maxHeight = Math.min(360, upwards ? above : below);
      style.maxHeight = `${Math.max(0, maxHeight)}px`;
      style.left = `${left}px`;
      style.top = upwards ? 'auto' : `${rect.bottom + gap}px`;
      style.bottom = upwards ? `${window.innerHeight - rect.top + gap}px` : 'auto';
    }
    positionPanel();
    window.addEventListener('resize', positionPanel);
    window.addEventListener('scroll', positionPanel, true);
    window.visualViewport?.addEventListener('resize', positionPanel);
    window.visualViewport?.addEventListener('scroll', positionPanel);
    return () => {
      window.removeEventListener('resize', positionPanel);
      window.removeEventListener('scroll', positionPanel, true);
      window.visualViewport?.removeEventListener('resize', positionPanel);
      window.visualViewport?.removeEventListener('scroll', positionPanel);
    };
  }, [open]);

  return <>
    <button ref={trigger} type="button" className="secondary skill-picker-trigger" popoverTarget={id}
      aria-expanded={open} aria-controls={id}>
      <CodeXml size={17} />
      <span>{selected.length ? `已选 ${selected.length} 个技能` : '选择 Skills'}</span>
      <ChevronDown size={15} />
    </button>
    <div ref={panel} id={id} popover="auto" className="skill-popover" role="group"
      aria-labelledby={`${id}-title`} onToggle={event => setOpen(event.newState === 'open')}>
      <div className="skill-popover-header">
        <h3 id={`${id}-title`}>本轮自选技能</h3>
        <button type="button" className="text-button" popoverTarget={id} popoverTargetAction="hide">完成</button>
      </div>
      {skills.length ? (
        <div className="context-items skill-options">
          {skills.map(item => (
            <label key={item.id}>
              <input type="checkbox" checked={selected.includes(item.id)} onChange={() => onToggle(item.id)} />
              <span>{item.name}{item.description && <small>{item.description}</small>}</span>
            </label>
          ))}
        </div>
      ) : <p className="muted">暂无自定义技能，可在「我的 Skills」上传。</p>}
    </div>
  </>;
}

interface Props {
  conversation: Conversation | null; documents: Document[]; skills: Skill[];
  onCreate: () => Promise<Conversation>; onRefresh: (id: string) => Promise<void>;
  onDocuments: () => Promise<void>; onError: (message: string) => void;
}

export default function Research(props: Props) {
  const [prompt, setPrompt] = useState('');
  const [documentIds, setDocumentIds] = useState<string[]>([]);
  const [skillIds, setSkillIds] = useState<string[]>([]);
  const [disabledBuiltins, setDisabledBuiltins] = useState<string[]>([]);
  const [contextOpen, setContextOpen] = useState(false);
  const bottom = useRef<HTMLDivElement>(null);
  const [sending, setSending] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [run, setRun] = useState<Run | null>(props.conversation?.active_run || null);
  const [canceling, setCanceling] = useState(false);
  const [view, setView] = useState<'chat' | 'trace'>('chat');
  const [traceRun, setTraceRun] = useState('');
  const uploadInput = useRef<HTMLInputElement>(null);
  const contextClose = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!contextOpen || !window.matchMedia('(max-width: 900px)').matches) return;
    const trigger = document.activeElement;
    contextClose.current?.focus();
    function closeOnEscape(event: KeyboardEvent) {
      if (event.key === 'Escape') setContextOpen(false);
    }
    window.addEventListener('keydown', closeOnEscape);
    return () => {
      window.removeEventListener('keydown', closeOnEscape);
      if (trigger instanceof HTMLElement && trigger.isConnected) trigger.focus();
    };
  }, [contextOpen]);
  const textarea = useRef<HTMLTextAreaElement>(null);
  const currentConversation = useRef(props.conversation?.id);
  currentConversation.current = props.conversation?.id;
  const messages = props.conversation?.messages || [];
  const isEmpty = messages.length === 0;
  useEffect(() => { bottom.current?.scrollIntoView({ block: 'nearest' }); }, [messages.at(-1)?.id]);
  const attachments = props.documents.filter(item => item.scope === 'attachment');
  const selectedDocuments = attachments.filter(item => documentIds.includes(item.id));
  const progress = useRun(run, () => {
    const id = currentConversation.current;
    setRun(null); setCanceling(false);
    if (id) void props.onRefresh(id).catch(error => props.onError(errorMessage(error)));
  });
  useEffect(() => { setRun(props.conversation?.active_run || null); }, [props.conversation?.active_run?.id]);

  async function send(event: FormEvent) {
    event.preventDefault();
    if (!prompt.trim() || sending || run) return;
    setSending(true);
    try {
      const conversation = props.conversation || await props.onCreate();
      const task = await post<Run>(`/conversations/${conversation.id}/runs`, { message: prompt.trim(), document_ids: documentIds, skill_ids: skillIds, disabled_builtin_skill_ids: disabledBuiltins });
      setPrompt(''); setRun(task); setTraceRun('');
      await props.onRefresh(conversation.id);
    } catch (error) { props.onError(errorMessage(error)); }
    finally { setSending(false); }
  }
  async function upload(files: FileList | null) {
    if (!files?.length) return;
    const body = new FormData(); body.set('scope', 'attachment');
    for (const file of files) body.append('files', file);
    setUploading(true);
    try {
      const uploaded = await api<Document[]>('/documents', { method: 'POST', body });
      setDocumentIds(current => [...new Set([...current, ...uploaded.filter(item => item.status !== 'failed').map(item => item.id)])]);
      await props.onDocuments();
      const failed = uploaded.filter(item => item.status === 'failed');
      if (failed.length) props.onError(failed.map(item => `${item.name}：${item.error || '解析失败'}`).join('；'));
    } catch (error) { props.onError(errorMessage(error)); }
    finally { setUploading(false); if (uploadInput.current) uploadInput.current.value = ''; }
  }
  const toggle = (id: string, setter: React.Dispatch<React.SetStateAction<string[]>>) => setter(current => current.includes(id) ? current.filter(value => value !== id) : [...current, id]);
  const traceId = traceRun || run?.id || props.conversation?.runs?.[0]?.id;
  const latestRun = props.conversation?.runs?.[0];
  const runError = progress.error || (!run && latestRun?.status === 'failed' ? latestRun.error : '');
  return <div className={`research-layout ${view === 'trace' ? 'trace-layout' : ''}`}>
    <div className={`research-main ${messages.length ? 'has-messages' : ''}`}>
      <div className="workspace-tabs">
        <div className="workspace-tabgroup" role="tablist" aria-label="研究视图">
          <button role="tab" aria-selected={view === 'chat'} onClick={() => setView('chat')} className={view === 'chat' ? 'active' : ''}><MessageSquare size={16} />对话</button>
          <button role="tab" aria-selected={view === 'trace'} onClick={() => { setView('trace'); setContextOpen(false); }} className={view === 'trace' ? 'active' : ''}><Layers3 size={16} />执行轨迹</button>
        </div>
        {view === 'chat' && <button className="context-toggle" type="button" aria-expanded={contextOpen} aria-controls="research-context" onClick={() => setContextOpen(!contextOpen)}><SlidersHorizontal size={16} />上下文</button>}
        {view === 'trace' && !!props.conversation?.runs?.length && (
          <select aria-label="选择任务轨迹" value={traceId} onChange={event => setTraceRun(event.target.value)}>
            {props.conversation.runs.map((item, index, all) => <option key={item.id} value={item.id}>任务 {all.length - index} · {runStatuses[item.status] || item.status}</option>)}
          </select>
        )}
      </div>
      <div className="workspace-body">
      <div className={view === 'chat' ? 'chat-content' : 'trace-content'}>
      {view === 'trace' ? <Trace runId={traceId} events={traceId === run?.id ? progress.events : []} active={traceId === run?.id} /> : <>
      {isEmpty && !run ? <div className="welcome">
        <div><h1>从一个问题，<wbr />深入研究</h1><p>多源检索、论文精读与推理，在同一个工作空间完成。</p></div>
        <img src="/research-optics.webp" alt="" width={1120} height={560} fetchPriority="high" />
      </div> : <section className="message-list" aria-label="对话内容">
        {messages.map(message => <article key={message.id} className={`message ${message.role}`}><div className="message-author">{message.role === 'user' ? '你' : 'ResearchAgent'}</div><Suspense fallback={<div className="plain-text">{message.content}</div>}><Markdown text={message.content} /></Suspense></article>)}
      </section>}
      <div ref={bottom} />
      {run && <section className="run-progress" aria-label="研究进度" aria-live="polite"><div className="run-heading"><LoaderCircle size={17} className="spin" /><strong>{progress.statuses.at(-1) || '正在启动研究任务…'}</strong></div>{progress.statuses.length > 1 && <details><summary>查看执行过程</summary><ol>{progress.statuses.slice(0, -1).map((status, index) => <li key={index}><Check size={13} />{status}</li>)}</ol></details>}{progress.text && <Suspense fallback={<div className="plain-text">{progress.text}</div>}><Markdown text={progress.text} /></Suspense>}{progress.connection && <p className="muted">{progress.connection}</p>}</section>}
      {runError && <div className="notice error" role="alert">{runError}</div>}

      </>}
      {run && progress.question && <QuestionCard key={progress.question.id} runId={run.id} question={progress.question} />}
      {view === 'chat' && <>
      <form className="composer" onSubmit={send}>
        <label className="sr-only" htmlFor="research-question">研究问题</label>
        <textarea ref={textarea} id="research-question" value={prompt} onChange={event => setPrompt(event.target.value)} placeholder="描述你的研究问题，或上传论文开始讨论…" maxLength={16000} rows={3} onKeyDown={event => { if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) { event.preventDefault(); event.currentTarget.form?.requestSubmit(); } }} />
        {selectedDocuments.length > 0 && <div className="selected-attachments">{selectedDocuments.map(item => <span key={item.id}><FileText size={13} />{item.name}<button type="button" aria-label={`移除附件 ${item.name}`} onClick={() => toggle(item.id, setDocumentIds)}><X size={13} /></button></span>)}</div>}
        <div className="composer-toolbar"><div><button type="button" className="secondary" onClick={() => uploadInput.current?.click()} disabled={uploading}>{uploading ? <LoaderCircle size={17} className="spin" /> : <Paperclip size={17} />}<span>上传文档</span></button><SkillPicker skills={props.skills.filter(item => !item.builtin)} selected={skillIds}
          onToggle={id => toggle(id, setSkillIds)} /></div>
          {run ? <button className="secondary" type="button" disabled={canceling} onClick={async () => { setCanceling(true); try { await post(`/runs/${run.id}/cancel`); } catch (error) { props.onError(errorMessage(error)); setCanceling(false); } }}><Square size={15} />{canceling ? '正在停止' : '停止研究'}</button> : <button className="primary" disabled={sending || uploading || !prompt.trim()}>{sending ? <LoaderCircle size={18} className="spin" /> : <>开始研究<ArrowRight size={18} /></>}</button>}
        </div>
      </form>
      {isEmpty && !run && <section className="templates" aria-labelledby="research-templates">
        <h2 id="research-templates">研究模板</h2>
        <div className="examples">
          {examples.map(({ Icon, tone, title, description, prompt: example }) => (
            <button key={title} type="button" onClick={() => { setPrompt(example); textarea.current?.focus(); }}>
              <span className="template-icon" data-tone={tone}><Icon size={21} strokeWidth={1.7} /></span>
              <span className="template-copy"><strong>{title}</strong><small>{description}</small></span>
              <ArrowRight className="template-arrow" size={16} />
            </button>
          ))}
        </div>
      </section>}
      </>}
      {view === 'trace' && run && <button className="secondary trace-stop" disabled={canceling} onClick={async () => { setCanceling(true); try { await post(`/runs/${run.id}/cancel`); } catch (error) { props.onError(errorMessage(error)); setCanceling(false); } }}><Square size={15} />停止研究</button>}
      </div>
      </div>
    </div>
    {contextOpen && <button className="context-backdrop" aria-label="关闭上下文面板" onClick={() => setContextOpen(false)} />}
    <aside id="research-context" aria-labelledby="context-title" className={`context-panel ${contextOpen ? 'is-open' : ''}`}>
      <button ref={contextClose} className="context-close icon-button" aria-label="关闭研究上下文" onClick={() => setContextOpen(false)}><X size={18} /></button>
      <h2 id="context-title">研究上下文</h2>
      <p className="context-intro">为本轮研究选择参考文档与技能。</p>
      <section className="context-section">
        <h3>本轮文档</h3>
        <button className="upload-area" onClick={() => uploadInput.current?.click()} disabled={uploading}
          onDragOver={event => event.preventDefault()} onDrop={event => { event.preventDefault(); if (!uploading) void upload(event.dataTransfer.files); }}>
          {uploading ? <LoaderCircle className="spin" size={24} /> : <Upload size={24} strokeWidth={1.55} />}
          <strong>{uploading ? '正在上传和解析…' : '拖放文件或点击上传'}</strong>
          <small>PDF、Markdown 或 TXT</small>
        </button>
      {attachments.length > 0 && <div className="context-items">{attachments.map(item => <label key={item.id} title={item.error || item.name}><input type="checkbox" checked={documentIds.includes(item.id)} disabled={item.status === 'failed'} onChange={() => toggle(item.id, setDocumentIds)} /><span>{item.name}{item.status === 'failed' && <small>解析失败</small>}</span></label>)}</div>}
      </section>
      <section className="context-section">
        <h3>内置技能</h3>
        <p className="automatic-skills">开启后按任务自动使用</p>
        <div className="builtin-skills">
          {props.skills.filter(item => item.builtin).map(item => {
            const { Icon, label, description, tone } = builtinPresentation[item.name as keyof typeof builtinPresentation] ??
              { Icon: CodeXml, label: item.name, description: item.description, tone: 'sky' };
            return (
              <label key={item.id} className="builtin-skill" title={item.name}>
                <span className="skill-icon" data-tone={tone}><Icon size={16} /></span>
                <span className="skill-copy"><strong>{label}</strong><small>{description}</small></span>
                <input type="checkbox" role="switch" className="skill-switch" aria-label={label}
                  checked={!disabledBuiltins.includes(item.id)} onChange={() => toggle(item.id, setDisabledBuiltins)} />
              </label>
            );
          })}
        </div>
    </section><ArtifactList artifacts={run ? [...(props.conversation?.artifacts || []), ...progress.artifacts.filter(item => !props.conversation?.artifacts?.some(saved => saved.id === item.id))] : props.conversation?.artifacts || []} /><div className="context-note"><Info size={17} /><span>文档仅在你选择的范围内使用。</span></div></aside>
    <input ref={uploadInput} type="file" multiple accept=".pdf,.md,.txt,.markdown" hidden onChange={event => void upload(event.target.files)} />
  </div>;
}
