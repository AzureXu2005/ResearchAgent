import { BookOpen, Brain, CodeXml, Layers3, LogOut, MessageCircle, Plus, Trash2, X } from 'lucide-react';
import type { Conversation, Page, User } from '../types';

const navigation = [
  { id: 'research' as Page, label: '研究工作台', Icon: Layers3 },
  { id: 'knowledge' as Page, label: '我的知识库', Icon: BookOpen },
  { id: 'skills' as Page, label: '我的 Skills', Icon: CodeXml },
  { id: 'memories' as Page, label: '长期记忆', Icon: Brain },
];
interface Props {
  user: User; page: Page; conversations: Conversation[]; selected: string | null; open: boolean;
  onPage: (page: Page) => void; onNew: () => void; onSelect: (id: string) => void;
  onDelete: (id: string) => void; onLogout: () => void; onClose: () => void;
}
export default function Sidebar(props: Props) {
  return <>
    {props.open && <button className="sidebar-backdrop" aria-label="关闭导航" onClick={props.onClose} />}
    <aside className={`sidebar ${props.open ? 'is-open' : ''}`}>
      <div className="brand"><img className="brand-mark" src="/brand.png" alt="" /><span>ResearchAgent</span><button className="icon-button mobile-close" aria-label="关闭导航" onClick={props.onClose}><X size={20} /></button></div>
      <button className="primary new-research" onClick={props.onNew}><Plus size={20} />新建研究</button>
      <nav aria-label="主要导航">{navigation.map(({ id, label, Icon }) => <button key={id} className={`nav-link ${props.page === id ? 'active' : ''}`} onClick={() => props.onPage(id)} aria-current={props.page === id ? 'page' : undefined}><Icon size={20} strokeWidth={1.7} />{label}</button>)}</nav>
      <div className="recent-heading">最近对话</div>
      <div className="conversation-list">
        {props.conversations.length === 0 ? <div className="empty-recent"><MessageCircle size={17} strokeWidth={1.6} /><span>暂无对话</span></div> : props.conversations.map(item => <div key={item.id} className={`conversation-link ${props.selected === item.id && props.page === 'research' ? 'selected' : ''}`}><button onClick={() => props.onSelect(item.id)} title={item.title}><MessageCircle size={15} strokeWidth={1.65} /><span>{item.title}</span></button><button className="icon-button delete-conversation" onClick={() => props.onDelete(item.id)} aria-label={`删除对话 ${item.title}`}><Trash2 size={14} /></button></div>)}
      </div>
      <div className="account"><span className="avatar">{props.user.name.slice(0, 1).toUpperCase()}</span><div><strong>{props.user.name}</strong><span title={props.user.email}>{props.user.email}</span></div><button className="icon-button" aria-label="退出登录" title="退出登录" onClick={props.onLogout}><LogOut size={18} /></button></div>
    </aside>
  </>;
}
