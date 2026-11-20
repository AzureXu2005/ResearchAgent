import { useCallback, useEffect, useRef, useState } from 'react';
import { AlertCircle, Folder, LoaderCircle, Menu, X } from 'lucide-react';
import { api, ApiError, errorMessage, post, remove } from './api';
import Auth from './components/Auth';
import Research from './components/Research';
import Resources from './components/Resources';
import Sidebar from './components/Sidebar';
import type { Conversation, Document, Health, Memory, Page, Skill, User } from './types';

const titles: Record<Page, string> = { research: '研究工作台', knowledge: '我的知识库', skills: '我的 Skills', memories: '长期记忆' };

export default function App() {
  const [user, setUser] = useState<User | null>(null);
  const [initializing, setInitializing] = useState(true);
  const [initialError, setInitialError] = useState('');
  const [page, setPage] = useState<Page>('research');
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [conversation, setConversation] = useState<Conversation | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [documents, setDocuments] = useState<Document[]>([]);
  const [skills, setSkills] = useState<Skill[]>([]);
  const [memories, setMemories] = useState<Memory[]>([]);
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [workspaceKey, setWorkspaceKey] = useState(0);
  const selectedRef = useRef(selected);
  selectedRef.current = selected;

  const loadResources = useCallback(async () => {
    const results = await Promise.allSettled([
      api<Conversation[]>('/conversations').then(setConversations),
      api<Document[]>('/documents').then(setDocuments),
      api<Skill[]>('/skills').then(setSkills),
      api<Memory[]>('/memories').then(setMemories),
    ]);
    const failure = results.find(result => result.status === 'rejected');
    if (failure?.status === 'rejected') throw failure.reason;
  }, []);
  const loadDocuments = useCallback(async () => { setDocuments(await api<Document[]>('/documents')); }, []);
  const refreshConversation = useCallback(async (id: string) => {
    const [result, list, memoryList] = await Promise.all([api<Conversation>(`/conversations/${id}`), api<Conversation[]>('/conversations'), api<Memory[]>('/memories')]);
    if (selectedRef.current === id) setConversation(result);
    setConversations(list);
    setMemories(memoryList);
  }, []);
  const initialize = useCallback(async () => {
    setInitializing(true); setInitialError('');
    try { setUser(await api<User>('/auth/me')); }
    catch (err) { if (!(err instanceof ApiError && err.status === 401)) setInitialError('暂时无法连接后端服务，请确认服务已启动。'); }
    finally { setInitializing(false); }
  }, []);

  useEffect(() => { void initialize(); }, [initialize]);
  useEffect(() => {
    const expire = () => { setUser(null); setConversation(null); setSelected(null); };
    window.addEventListener('session-expired', expire);
    return () => window.removeEventListener('session-expired', expire);
  }, []);
  useEffect(() => {
    if (!user) return;
    void loadResources().catch(err => setError(errorMessage(err)));
    const check = () => void api<Health>('/health').then(setHealth).catch(() => setHealth(null));
    check(); const timer = setInterval(check, 30000);
    return () => clearInterval(timer);
  }, [user, loadResources]);
  useEffect(() => {
    if (!user || !documents.some(item => ['uploaded', 'processing', 'indexing'].includes(item.status))) return;
    const timer = setInterval(() => void loadDocuments().catch(() => {}), 2500);
    return () => clearInterval(timer);
  }, [user, documents, loadDocuments]);

  const navigate = (next: Page) => { setPage(next); setSidebarOpen(false); setError(''); if (next === 'memories') void api<Memory[]>('/memories').then(setMemories).catch(err => setError(errorMessage(err))); };
  const newResearch = () => { setConversation(null); setSelected(null); selectedRef.current = null; setWorkspaceKey(value => value + 1); navigate('research'); };
  async function createConversation() {
    const created = await post<Conversation>('/conversations', {});
    setConversation({ ...created, messages: [], artifacts: [] });
    setSelected(created.id); selectedRef.current = created.id;
    setConversations(current => [created, ...current]);
    return created;
  }
  async function selectConversation(id: string) {
    setSelected(id); selectedRef.current = id; setLoading(true); navigate('research');
    try {
      const result = await api<Conversation>(`/conversations/${id}`);
      if (selectedRef.current === id) { setConversation(result); setWorkspaceKey(value => value + 1); }
    } catch (err) { setError(errorMessage(err)); }
    finally { if (selectedRef.current === id) setLoading(false); }
  }
  async function deleteConversation(id: string) {
    if (!confirm('删除这个对话及其研究产物？')) return;
    try { await remove(`/conversations/${id}`); setConversations(current => current.filter(item => item.id !== id)); if (selected === id) newResearch(); }
    catch (err) { setError(errorMessage(err)); }
  }
  async function logout() {
    try { await post('/auth/logout'); setUser(null); setSelected(null); setConversation(null); setConversations([]); setDocuments([]); setSkills([]); setMemories([]); setError(''); setWorkspaceKey(value => value + 1); }
    catch (err) { setError(errorMessage(err)); }
  }

  if (initializing) return <div className="boot"><img className="brand-mark" src="/brand.png" alt="" /><LoaderCircle className="spin" size={22} /><p>正在打开研究空间…</p></div>;
  if (initialError) return <div className="boot"><AlertCircle size={30} /><p>{initialError}</p><button className="primary" onClick={() => void initialize()}>重新连接</button></div>;
  if (!user) return <Auth onLogin={setUser} />;
  return <div className="app-shell">
    <Sidebar user={user} page={page} conversations={conversations} selected={selected} open={sidebarOpen} onPage={navigate} onNew={newResearch} onSelect={id => void selectConversation(id)} onDelete={id => void deleteConversation(id)} onLogout={() => void logout()} onClose={() => setSidebarOpen(false)} />
    <div className="main-shell"><header className="topbar"><div><button className="icon-button mobile-menu" aria-label="打开导航" onClick={() => setSidebarOpen(true)}><Menu size={22} /></button><h2>{titles[page]}</h2></div><span><Folder size={17} strokeWidth={1.6} />本地工作区</span></header>
      {error && <div className="notice error global-notice" role="alert"><AlertCircle size={17} /><span>{error}</span><button className="icon-button" aria-label="关闭提示" onClick={() => setError('')}><X size={16} /></button></div>}
      {health && !health.services.model && page === 'research' && <div className="notice setup-notice"><InfoIcon /><span>模型尚未连接。配置 DeepSeek API Key 后即可开始研究；你现在可以上传文档和管理知识。</span></div>}
      {health && !health.services.knowledge && page === 'knowledge' && <div className="notice setup-notice"><InfoIcon /><span>知识库检索尚未连接。请配置 Qdrant Cloud 与嵌入模型服务，完成后可重试建立索引。</span></div>}
      {loading && page === 'research' ? <div className="page-loading"><LoaderCircle className="spin" size={25} />正在读取对话…</div> : page === 'research' ? <Research key={workspaceKey} conversation={conversation} documents={documents} skills={skills} onCreate={createConversation} onRefresh={refreshConversation} onDocuments={loadDocuments} onError={setError} /> : <Resources key={page} page={page} documents={documents} skills={skills} memories={memories} onRefresh={loadResources} onError={setError} />}
    </div>
  </div>;
}

function InfoIcon() { return <AlertCircle size={17} />; }
