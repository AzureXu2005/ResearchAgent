import { lazy, Suspense, useEffect, useRef, useState, type FormEvent } from 'react';
import { ArrowRight, BookOpen, Check, ChevronDown, CodeXml, Download, FileText, Info, Lightbulb, LoaderCircle, Paperclip, Search, Square, Upload, X } from 'lucide-react';
import { api, errorMessage, post } from '../api';
import { useRun } from '../hooks/useRun';
import Trace, { QuestionCard } from './Trace';
import type { Artifact, Conversation, Document, Run, Skill } from '../types';

const Markdown = lazy(() => import('./Markdown'));
const examples = [
  { Icon: Search, title: '多角度文献检索', description: '围绕一个研究问题，系统检索相关文献并梳理研究脉络。', prompt: '请帮我查找 2024—2026 年顶刊顶会上，使用多个颜色空间联合进行自然图像、医学图像或遥感图像深度学习的论文。请从不同来源检索，并核实发表信息。' },
  { Icon: FileText, title: '深入理解一篇论文', description: '上传论文，进行内容解读、方法剖析与关键问题讨论。', prompt: '请深入解读我上传的论文：它解决什么问题？核心方法是什么？使用了哪些数据集、评测指标和消融实验？请给出页码依据。' },
  { Icon: Lightbulb, title: '探索研究创新点', description: '基于已有研究，分析空白与局限，启发可能的创新方向。', prompt: '我想进行心电方向自监督模型的创新，请根据近年顶会论文梳理现有方法、尚未解决的问题，并提出可验证的创新假设和实验方案。' },
  { Icon: CodeXml, title: '推导、编程与可视化', description: '完成公式推导、算法实现、数据分析与结果可视化。', prompt: '请解释对比学习 InfoNCE 损失的推导过程，给出清晰的 PyTorch 实现，并生成一个 SVG 流程图。' },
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
  const [skillsOpen, setSkillsOpen] = useState(false);
  const [contextOpen, setContextOpen] = useState(false);
  const bottom = useRef<HTMLDivElement>(null);
  const [sending, setSending] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [run, setRun] = useState<Run | null>(props.conversation?.active_run || null);
  const [canceling, setCanceling] = useState(false);
  const [view, setView] = useState<'chat' | 'trace'>('chat');
  const [traceRun, setTraceRun] = useState('');
  const uploadInput = useRef<HTMLInputElement>(null);
  const textarea = useRef<HTMLTextAreaElement>(null);
  const currentConversation = useRef(props.conversation?.id);
  currentConversation.current = props.conversation?.id;
  const messages = props.conversation?.messages || [];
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
      <div className="workspace-tabs" role="tablist"><button role="tab" aria-selected={view === 'chat'} onClick={() => setView('chat')} className={view === 'chat' ? 'active' : ''}>对话</button><button role="tab" aria-selected={view === 'trace'} onClick={() => setView('trace')} className={view === 'trace' ? 'active' : ''}>执行轨迹</button>{view === 'trace' && !!props.conversation?.runs?.length && <select aria-label="选择任务轨迹" value={traceId} onChange={event => setTraceRun(event.target.value)}>{props.conversation.runs.map((item, index) => <option key={item.id} value={item.id}>任务 {props.conversation!.runs!.length - index} · {item.status}</option>)}</select>}</div>
      {view === 'trace' ? <Trace runId={traceId} events={traceId === run?.id ? progress.events : []} active={traceId === run?.id} /> : <>
      {messages.length === 0 && !run ? <div className="welcome"><BookOpen size={68} strokeWidth={1.45} /><h1>从一个问题，开始深入研究</h1><p>多源检索、论文精读与推理，在同一个工作空间完成。</p></div> : <section className="message-list" aria-label="对话内容">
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
        <textarea ref={textarea} id="research-question" value={prompt} onChange={event => setPrompt(event.target.value)} placeholder="描述你的研究问题，或上传论文开始讨论…" maxLength={16000} rows={4} onKeyDown={event => { if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) { event.preventDefault(); event.currentTarget.form?.requestSubmit(); } }} />
        {selectedDocuments.length > 0 && <div className="selected-attachments">{selectedDocuments.map(item => <span key={item.id}><FileText size={13} />{item.name}<button type="button" aria-label={`移除附件 ${item.name}`} onClick={() => toggle(item.id, setDocumentIds)}><X size={13} /></button></span>)}</div>}
        <div className="composer-toolbar"><div><button type="button" className="secondary" onClick={() => uploadInput.current?.click()} disabled={uploading}>{uploading ? <LoaderCircle size={17} className="spin" /> : <Paperclip size={17} />}<span>上传文档</span></button><button type="button" className="secondary" onClick={() => setSkillsOpen(!skillsOpen)} aria-expanded={skillsOpen}><CodeXml size={17} /><span>{skillIds.length ? `${skillIds.length} 个 Skills` : '选择 Skills'}</span><ChevronDown size={15} /></button></div>
          {run ? <button className="secondary" type="button" disabled={canceling} onClick={async () => { setCanceling(true); try { await post(`/runs/${run.id}/cancel`); } catch (error) { props.onError(errorMessage(error)); setCanceling(false); } }}><Square size={15} />{canceling ? '正在停止' : '停止研究'}</button> : <button className="primary" disabled={sending || uploading || !prompt.trim()}>{sending ? <LoaderCircle size={18} className="spin" /> : <>开始研究<ArrowRight size={18} /></>}</button>}
        </div>
      </form>
      {messages.length === 0 && !run && <div className="examples">{examples.map(({ Icon, title, description, prompt: example }) => <button key={title} onClick={() => { setPrompt(example); textarea.current?.focus(); }}><Icon size={24} strokeWidth={1.7} /><strong>{title}</strong><span>{description}</span></button>)}</div>}
      </>}
      {view === 'trace' && run && <button className="secondary trace-stop" disabled={canceling} onClick={async () => { setCanceling(true); try { await post(`/runs/${run.id}/cancel`); } catch (error) { props.onError(errorMessage(error)); setCanceling(false); } }}><Square size={15} />停止研究</button>}
    </div>
    <button className="context-toggle secondary" onClick={() => setContextOpen(!contextOpen)}>研究上下文与产物</button>
    <aside className={`context-panel ${contextOpen ? 'is-open' : ''}`}><button className="context-close icon-button" aria-label="关闭研究上下文" onClick={() => setContextOpen(false)}><X size={18} /></button><h2>研究上下文</h2><section><h3>本轮文档</h3><button className="upload-area" onClick={() => uploadInput.current?.click()} disabled={uploading}>{uploading ? <LoaderCircle className="spin" size={24} /> : <Upload size={24} strokeWidth={1.5} />}<span>{uploading ? '正在上传和解析…' : '上传 PDF、Markdown 或 TXT'}</span></button>
      {attachments.length > 0 && <div className="context-items">{attachments.map(item => <label key={item.id} title={item.error || item.name}><input type="checkbox" checked={documentIds.includes(item.id)} disabled={item.status === 'failed'} onChange={() => toggle(item.id, setDocumentIds)} /><span>{item.name}{item.status === 'failed' && <small>解析失败</small>}</span></label>)}</div>}
    </section><section><h3>技能</h3><p className="muted automatic-skills">勾选的内置技能按任务自动启用；取消勾选可关闭</p><div className="builtin-skills">{props.skills.filter(item => item.builtin).map(item => <label key={item.id} title={item.description}><input type="checkbox" checked={!disabledBuiltins.includes(item.id)} onChange={() => toggle(item.id, setDisabledBuiltins)} />{item.name}</label>)}</div><h3>本轮自选 Skills</h3><button className="secondary skill-selector" onClick={() => setSkillsOpen(!skillsOpen)} aria-expanded={skillsOpen}><CodeXml size={17} /><span>{skillIds.length ? `已选择 ${skillIds.length} 个技能` : '选择适合本次任务的技能'}</span><ChevronDown size={15} /></button>
      {skillsOpen && <div className="context-items skill-options">{props.skills.some(item => !item.builtin) ? props.skills.filter(item => !item.builtin).map(item => <label key={item.id}><input type="checkbox" checked={skillIds.includes(item.id)} onChange={() => toggle(item.id, setSkillIds)} /><span>{item.name}<small>{item.description}</small></span></label>) : <p className="muted">暂无技能。请前往「我的 Skills」上传 SKILL.md。</p>}</div>}
    </section><ArtifactList artifacts={run ? [...(props.conversation?.artifacts || []), ...progress.artifacts.filter(item => !props.conversation?.artifacts?.some(saved => saved.id === item.id))] : props.conversation?.artifacts || []} /><div className="context-note"><Info size={17} /><span>文档仅在你选择的范围内使用。</span></div></aside>
    <input ref={uploadInput} type="file" multiple accept=".pdf,.md,.txt,.markdown" hidden onChange={event => void upload(event.target.files)} />
  </div>;
}
