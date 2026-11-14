import { useEffect, useRef, useState } from 'react';
import { api } from '../api';
import type { Artifact, Clarification, Run, RunEvent } from '../types';

const terminal = new Set(['completed', 'failed', 'cancelled', 'canceled', 'interrupted']);

/** Replay from the last sequence after reconnect; server runs survive tab navigation. */
export function useRun(run: Run | null, onComplete: () => void) {
  const [text, setText] = useState('');
  const [statuses, setStatuses] = useState<string[]>([]);
  const [artifacts, setArtifacts] = useState<Artifact[]>([]);
  const [error, setError] = useState('');
  const [connection, setConnection] = useState('');
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [question, setQuestion] = useState<Clarification | null>(null);
  const done = useRef(onComplete);
  done.current = onComplete;

  useEffect(() => {
    if (!run?.id) return;
    setText(''); setStatuses([]); setArtifacts([]); setError(''); setConnection('');
    setEvents([]); setQuestion(null);
    let stopped = false;
    let sequence = 0;
    let source: EventSource;
    let timer: ReturnType<typeof setTimeout>;
    let reconnects = 0;
    const finish = () => {
      if (stopped) return;
      stopped = true;
      source?.close(); clearTimeout(timer);
      setConnection(''); setQuestion(null); done.current();
    };
    const connect = () => {
      if (stopped) return;
      source = new EventSource(`/api/runs/${run.id}/events?after=${sequence}`, { withCredentials: true });
      source.onopen = () => { setConnection(''); reconnects = 0; };
      source.onmessage = event => {
        let data: RunEvent;
        try { data = JSON.parse(event.data); } catch { return; }
        if (data.seq && data.seq <= sequence) return;
        sequence = Math.max(sequence, data.seq || 0);
        setEvents(current => [...current, data]);
        if (data.type === 'clarification' && data.id && data.question) setQuestion({ id: data.id, question: data.question, reason: data.reason || '', options: data.options || [] });
        if (data.type === 'clarification_answered') setQuestion(null);
        if (data.type === 'delta') setText(current => current + (data.text || ''));
        if (data.type === 'status' && data.message) setStatuses(current => [...current.slice(-19), data.message!]);
        if (data.type === 'artifact' && data.id && data.name) setArtifacts(current => current.some(item => item.id === data.id) ? current : [...current, { id: data.id!, name: data.name!, media_type: data.media_type || 'text/plain' }]);
        if (data.type === 'error') setError(data.message || '本次任务未完成，请稍后重试。');
        if (data.type === 'done') finish();
      };
      source.onerror = () => {
        source.close();
        if (stopped) return;
        setConnection('连接中断，正在恢复任务进度…');
        timer = setTimeout(async () => {
          try {
            const current = await api<Run>(`/runs/${run.id}`);
            if (terminal.has(current.status)) {
              if (current.error) setError(current.error);
              finish(); return;
            }
          } catch { /* A temporary network error should not discard this run. */ }
          connect();
        }, Math.min(1500 * 2 ** reconnects++, 15000));
      };
    };
    connect();
    return () => { stopped = true; source?.close(); clearTimeout(timer); };
  }, [run?.id]);

  return { text, statuses, artifacts, error, connection, events, question };
}
