import { useEffect, useMemo, useState } from 'react';
import { CheckCircle2, Clock3, CodeXml, Layers, LoaderCircle, Search, Sparkles, Wrench, XCircle } from 'lucide-react';
import { api, errorMessage, post } from '../api';
import type { Clarification, RunEvent } from '../types';

interface Step {
  id: string; name: string; kind: string; status: string; input?: unknown; output?: unknown;
  schema?: unknown; duration_ms?: number; timestamp?: string;
}
const display = (value: unknown) => typeof value === 'string' ? value : JSON.stringify(value, null, 2) || '暂无数据';
const states: Record<string, string> = { running: '执行中', completed: '已完成', failed: '失败', cancelled: '已取消' };
const phases = { foreground: '本轮执行', memory: '长期记忆', context: '会话笔记' };
const tabs = ['概览', '参数', '结果', 'Schema', '计时'];

export default function Trace({ runId, events, active }: { runId?: string; events: RunEvent[]; active: boolean }) {
  const [saved, setSaved] = useState<RunEvent[]>([]);
  const [error, setError] = useState('');
  const [selected, setSelected] = useState('');
  const [filter, setFilter] = useState('');
  const [tab, setTab] = useState('结果');
  useEffect(() => {
    let valid = true;
    setSaved([]); setSelected(''); setError('');
    if (runId) void api<RunEvent[]>(`/runs/${runId}/trace`).then(data => { if (valid) setSaved(data); }).catch(err => { if (valid) setError(errorMessage(err)); });
    return () => { valid = false; };
  }, [runId, active]);
  const all = useMemo(() => {
    const unique = new Map<number, RunEvent>();
    for (const event of [...saved, ...events]) unique.set(event.seq, event);
    return [...unique.values()].sort((a, b) => a.seq - b.seq);
  }, [saved, events]);
  const steps = useMemo(() => {
    const map = new Map<string, Step>();
    for (const event of all) {
      if (event.type === 'step_start' && event.id) map.set(event.id, { ...event, id: event.id, name: event.name || '', kind: event.kind || 'tool', status: event.status || 'running' });
      if (event.type === 'step_end' && event.id) {
        const previous = map.get(event.id);
        if (previous) map.set(event.id, { ...previous, status: event.status || 'completed', output: event.output, duration_ms: event.duration_ms });
      }
    }
    const terminal = [...all].reverse().find(event => event.type === 'done');
    return [...map.values()].map(step => terminal && step.status === 'running' ? { ...step, status: terminal.status === 'cancelled' ? 'cancelled' : 'failed', output: step.output ?? '任务结束前未收到该步骤的完整结果。' } : step);
  }, [all]);
  const visible = steps.filter(step => `${step.name} ${display(step.input)} ${display(step.output)}`.toLowerCase().includes(filter.toLowerCase()));
  const detail = steps.find(step => step.id === selected) || visible.at(-1);
  const elapsed = steps.filter(step => step.kind === 'agent').reduce((sum, step) => sum + (step.duration_ms || 0), 0);
  const usage = all.filter(event => event.type === 'api_usage' && event.usage);
  return <section className="trace" aria-label="执行轨迹">
    <div className="trace-toolbar"><span><Clock3 size={16} />阶段累计 {(elapsed / 1000).toFixed(1)}s</span><span><Sparkles size={16} />阶段 {steps.filter(s => s.kind === 'agent').length}</span><span><Layers size={16} />调用 {steps.filter(s => s.kind === 'tool').length}</span><label className="trace-search"><Search size={16} /><input aria-label="搜索执行轨迹" placeholder="搜索步骤、参数或结果" value={filter} onChange={e => setFilter(e.target.value)} /></label></div>
    {!!usage.length && <details className="trace-usage"><summary>API 用量</summary>
      {usage.map(event => <div key={event.seq}><strong>{event.phase ? phases[event.phase] : '执行'}</strong>
        <ul>{Object.entries(event.usage || {}).map(([service, entry]) => <li key={service}>
          <span>{service}</span> · 请求 {entry.attempts ?? 0} 次，成功 {entry.successes ?? 0} 次
          {(service === 'deepseek.search' || service === 'deepseek.fetch') && ` · 符合计费条件 ${entry.billable_requests ?? 0} 次`}
          {entry.input_tokens !== undefined && ` · 输入 ${entry.input_tokens.toLocaleString()} tokens`}
          {entry.cached_input_tokens !== undefined && `（缓存命中 ${entry.cached_input_tokens.toLocaleString()}）`}
          {entry.output_tokens !== undefined && ` · 输出 ${entry.output_tokens.toLocaleString()} tokens`}
        </li>)}</ul>
      </div>)}
    </details>}
    <div className="trace-timeline" aria-label="调用顺序概览">{['input', 'agent', 'tool'].map(kind => <div className={`timeline-row ${kind}`} key={kind}><span>{kind === 'input' ? '输入' : kind === 'agent' ? '模型' : '工具'}</span><div className="timeline-track">{kind === 'input' ? <i className="input-mark" /> : steps.map((step, index) => step.kind === kind && <button key={step.id} title={`${step.name} · ${states[step.status]}`} aria-label={`定位 ${step.name} 第 ${index + 1} 步`} onClick={() => setSelected(step.id)} className={`${step.status} ${detail?.id === step.id ? 'selected' : ''}`} style={{ left: `${index / Math.max(steps.length, 1) * 95}%`, width: `${Math.max(1, 90 / Math.max(steps.length, 1))}%` }} />)}</div></div>)}</div>
    {error && <p role="alert" className="notice error">{error}</p>}
    {all.filter(event => event.type === 'error').map(event => <p key={event.seq} role="alert" className="notice error">{event.message}</p>)}
    {!steps.length ? <div className="empty-state"><CodeXml size={32} /><h3>执行轨迹将显示在这里</h3><p>提交任务后，可以逐步查看操作、工具参数、结果与耗时。</p></div> : <div className="trace-split"><div className="trace-list" role="list" aria-label="执行步骤">{visible.map((step, index) => <button role="listitem" className={`trace-row ${detail?.id === step.id ? 'selected' : ''}`} key={step.id} onClick={() => setSelected(step.id)}>
      <span className={`step-state ${step.status}`}>{step.status === 'running' ? <LoaderCircle size={17} className="spin" /> : step.status === 'completed' ? <CheckCircle2 size={17} /> : <XCircle size={17} />}</span>
      <span className={`step-icon ${step.kind}`}>{step.kind === 'tool' ? <Wrench size={17} /> : <Sparkles size={17} />}</span><span className="trace-row-content"><strong>{step.name}</strong><small>{display(step.output ?? step.input).replace(/\s+/g, ' ').slice(0, 150)}</small></span><span className="trace-time">{step.duration_ms === undefined ? '…' : `${(step.duration_ms / 1000).toFixed(1)}s`}<small>第 {index + 1} 步</small></span>
    </button>)}{!visible.length && <p className="muted">没有匹配的执行记录。</p>}</div>
      <div className="trace-detail">{detail && <><h3>{detail.kind === 'tool' ? <Wrench size={19} /> : <Sparkles size={19} />}{detail.kind === 'tool' ? '工具' : '模型'} · {detail.name}</h3><div className="detail-tabs" role="tablist">{tabs.map(item => <button role="tab" aria-selected={tab === item} key={item} onClick={() => setTab(item)} className={tab === item ? 'active' : ''}>{item}</button>)}</div>
        {tab === '概览' ? <dl><dt>名称</dt><dd>{detail.name}</dd><dt>状态</dt><dd>{states[detail.status]}</dd><dt>类型</dt><dd>{detail.kind === 'tool' ? '工具调用' : '独立 agent 阶段'}</dd></dl> : tab === '计时' ? <dl><dt>开始时间</dt><dd>{detail.timestamp ? new Date(detail.timestamp).toLocaleString() : '未记录'}</dd><dt>耗时（含工具与等待）</dt><dd>{detail.duration_ms === undefined ? '执行中' : `${detail.duration_ms} ms`}</dd></dl> : <pre>{display(tab === '参数' ? detail.input : tab === 'Schema' ? detail.schema : detail.output)}</pre>}
      </>}</div></div>}
    <p className="trace-caption">显示实际阶段产出与工具结果；时间条表示调用顺序。原始记录仅对当前账户可见。</p>
  </section>;
}

export function QuestionCard({ runId, question }: { runId: string; question: Clarification }) {
  const [answer, setAnswer] = useState('');
  const [sending, setSending] = useState(false);
  const [error, setError] = useState('');
  return <form className="clarification" onSubmit={async event => {
    event.preventDefault(); setSending(true); setError('');
    try { await post(`/runs/${runId}/answers`, { question_id: question.id, answer }); }
    catch (err) { setError(errorMessage(err)); setSending(false); }
  }}><h3>需要补充一个关键信息</h3><h4>{question.question}</h4><p>{question.reason}</p><div className="question-options">{question.options.map(option => <label key={option} className={answer === option ? 'selected' : ''}><input type="radio" name={question.id} checked={answer === option} onChange={() => setAnswer(option)} />{option}</label>)}</div><textarea aria-label="补充回答" placeholder="也可以输入你的回答" value={answer} onChange={event => setAnswer(event.target.value)} maxLength={4000} rows={2} /><button className="primary" disabled={sending || !answer.trim()}>{sending ? '正在继续…' : '提交并继续'}</button>{error && <p className="notice error" role="alert">{error}</p>}</form>;
}
