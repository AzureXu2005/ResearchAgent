import { useRef, useState, type FormEvent } from 'react';
import { BookOpen, Brain, CodeXml, Download, FileText, LoaderCircle, Plus, Pencil, RotateCw, Trash2, Upload } from 'lucide-react';
import { api, errorMessage, post, remove } from '../api';
import type { Document, Memory, Page, Skill } from '../types';

const statuses: Record<string, string> = { uploaded: '等待处理', processing: '解析中', indexing: '建立索引中', ready: '可用', failed: '处理失败' };
interface Props {
  page: Exclude<Page, 'research'>; documents: Document[]; skills: Skill[]; memories: Memory[];
  onRefresh: () => Promise<void>; onError: (message: string) => void;
}

function Empty({ kind }: { kind: Props['page'] }) {
  const data = {
    knowledge: { Icon: BookOpen, tone: 'mint', title: '把重要文献，沉淀为自己的知识', description: '批量上传 PDF、Markdown 或 TXT。建立索引后，研究时可检索你的知识库。' },
    skills: { Icon: CodeXml, tone: 'lilac', title: '让研究方式更贴合你的习惯', description: '支持 SKILL.md 或包含导航与资源的 ZIP 技能包。内置技能按任务自动启用。' },
    memories: { Icon: Brain, tone: 'apricot', title: '让每一次研究都有所延续', description: 'Agent 会记录你明确表达的长期偏好、项目和方向。你可以新增、编辑或删除。' },
  }[kind];
  return <div className="resource-empty"><span className="resource-empty-icon" data-tone={data.tone}><data.Icon size={28} strokeWidth={1.6} /></span><h2>{data.title}</h2><p>{data.description}</p></div>;
}

export default function Resources(props: Props) {
  const [busy, setBusy] = useState('');
  const [memoryForm, setMemoryForm] = useState(false);
  const [editing, setEditing] = useState<Memory | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const knowledge = props.documents.filter(item => item.scope === 'knowledge');
  const currentCount = props.page === 'knowledge' ? knowledge.length : props.page === 'skills' ? props.skills.length : props.memories.length;
  const meta = {
    knowledge: { title: '我的知识库', description: '将分散的文献，整理成可持续检索的私人知识。', action: '上传文档', Icon: Upload },
    skills: { title: '我的 Skills', description: '将专业方法与工作习惯，变成可重复使用的技能。', action: '上传 Skill', Icon: Upload },
    memories: { title: '长期记忆', description: '你掌控哪些偏好与研究背景，会被带入后续对话。', action: '添加记忆', Icon: Plus },
  }[props.page];

  async function action(id: string, callback: () => Promise<unknown>) {
    setBusy(id);
    try { await callback(); await props.onRefresh(); }
    catch (error) { props.onError(errorMessage(error)); }
    finally { setBusy(''); }
  }
  async function upload(files: FileList | null) {
    if (!files?.length) return;
    const body = new FormData();
    if (props.page === 'knowledge') {
      body.set('scope', 'knowledge');
      for (const file of files) body.append('files', file);
    } else body.append('file', files[0]);
    await action('upload', async () => {
      const result = await api<Document[] | Skill>(props.page === 'knowledge' ? '/documents' : '/skills', { method: 'POST', body });
      if (Array.isArray(result)) {
        const failed = result.filter(item => item.status === 'failed');
        if (failed.length) props.onError(failed.map(item => `${item.name}：${item.error || '处理失败'}`).join('；'));
      }
    });
    if (input.current) input.current.value = '';
  }
  async function addMemory(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); const form = event.currentTarget;
    const data = new FormData(form);
    await action('memory', async () => {
      const body = { kind: data.get('kind'), content: data.get('content') };
      if (editing) await api(`/memories/${editing.id}`, { method: 'PATCH', body: JSON.stringify(body) });
      else await post('/memories', body);
      form.reset(); setMemoryForm(false); setEditing(null);
    });
  }
  return <section className="resource-page"><div className="resource-heading"><div><h1>{meta.title}</h1><p>{meta.description}</p></div><button className="primary" disabled={!!busy} onClick={() => { if (props.page === 'memories') { setEditing(null); setMemoryForm(!memoryForm); } else input.current?.click(); }}>{busy === 'upload' ? <LoaderCircle size={17} className="spin" /> : <meta.Icon size={17} />}{meta.action}</button></div>
    {props.page === 'knowledge' && <div className="resource-help"><FileText size={17} /><span>支持文字型 PDF、Markdown、TXT；单文件最多 25 MB。扫描版 PDF 请先进行 OCR。</span></div>}
    {props.page === 'skills' && <details className="skill-help"><summary>SKILL.md 格式示例</summary><p>支持 .md（64 KB）或 .zip（5 MB），description 最长 1000 个字符。ZIP 内包含一个 SKILL.md，可带 references、scripts、assets；入口与目录按需读取，脚本只读不执行。</p><pre>{'---\nname: paper-review\ndescription: 按研究问题、方法和证据评估论文\n---\n先明确研究问题，再分析方法与实验。\n区分论文结论、推断与尚未验证的假设。'}</pre></details>}
    {memoryForm && props.page === 'memories' && <form key={editing?.id || "new"} className="memory-form" onSubmit={addMemory}><label>记忆类型<select name="kind" defaultValue={editing?.kind || "preference"}><option value="preference">偏好</option><option value="project">长期项目</option><option value="direction">研究方向</option><option value="fact">背景事实</option></select></label><label className="memory-content">内容<textarea name="content" defaultValue={editing?.content || ""} required maxLength={2000} rows={3} placeholder="例如：技术问题请先给结论，再列出依据和验证方法。" /></label><div className="form-actions"><button type="button" className="secondary" onClick={() => setMemoryForm(false)}>取消</button><button className="primary" disabled={!!busy}>{busy === 'memory' ? '保存中…' : '保存记忆'}</button></div></form>}
    {currentCount === 0 ? <Empty kind={props.page} /> : props.page === 'knowledge' ? <div className="document-table"><div className="table-head"><span>文档名称</span><span>状态</span><span>片段</span><span>操作</span></div>{knowledge.map(item => <div className="document-row" key={item.id}><div className="document-name"><span className="resource-item-icon" data-tone="mint"><FileText size={19} /></span><div><strong>{item.name}</strong><small>{new Date(item.created_at).toLocaleDateString('zh-CN')}{item.error && <span className="inline-error">{item.error}</span>}</small></div></div><span className={`status ${item.status}`}>{['processing', 'indexing'].includes(item.status) && <LoaderCircle size={12} className="spin" />}{statuses[item.status] || item.status}</span><span className="chunk-count">{item.chunk_count || '—'}</span><div className="row-actions"><a href={`/api/documents/${item.id}/download`} className="icon-button" aria-label={`下载 ${item.name}`} title="下载原文"><Download size={17} /></a>{['failed', 'uploaded'].includes(item.status) && <button className="icon-button" disabled={!!busy} onClick={() => void action(item.id, () => post(`/documents/${item.id}/index`))} aria-label={`重新索引 ${item.name}`} title="重新索引"><RotateCw size={16} className={busy === item.id ? 'spin' : ''} /></button>}<button className="icon-button danger" disabled={!!busy} onClick={() => { if (confirm(`删除「${item.name}」及其知识库索引？`)) void action(item.id, () => remove(`/documents/${item.id}`)); }} aria-label={`删除 ${item.name}`}><Trash2 size={16} /></button></div></div>)}</div> : props.page === 'skills' ? <div className="resource-list">{props.skills.map(item => <div className="resource-row" key={item.id}><span className="resource-item-icon" data-tone="lilac"><CodeXml size={19} /></span><div><h3>{item.name}{item.builtin && <small className="builtin-label">上游原版 · 按需启用</small>}</h3><p>{item.description}</p>{item.source_url && <a href={item.source_url} target="_blank" rel="noreferrer">查看上游来源</a>}</div>{!item.builtin && <button className="icon-button danger" disabled={!!busy} aria-label={`删除技能 ${item.name}`} onClick={() => { if (confirm(`删除技能「${item.name}」？`)) void action(item.id, () => remove(`/skills/${item.id}`)); }}><Trash2 size={17} /></button>}</div>)}</div> : <div className="resource-list">{props.memories.map(item => <div className="resource-row" key={item.id}><span className="resource-item-icon" data-tone="apricot"><Brain size={19} /></span><div><span className="memory-kind">{{ preference: '偏好', project: '长期项目', direction: '研究方向' }[item.kind] || item.kind}</span><small className="memory-source">{item.source === "automatic" ? "智能体自动记录" : "用户维护"}</small><p>{item.content}</p></div><button className="icon-button" disabled={!!busy} aria-label="编辑记忆" onClick={() => { setEditing(item); setMemoryForm(true); }}><Pencil size={17} /></button><button className="icon-button danger" disabled={!!busy} aria-label="删除记忆" onClick={() => { if (confirm('删除这条长期记忆？')) void action(item.id, () => remove(`/memories/${item.id}`)); }}><Trash2 size={17} /></button></div>)}</div>}
    <input ref={input} hidden type="file" accept={props.page === 'knowledge' ? '.pdf,.md,.markdown,.txt' : '.md,.zip'} multiple={props.page === 'knowledge'} onChange={event => void upload(event.target.files)} />
  </section>;
}
