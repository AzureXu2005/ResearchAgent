import { useState, type FormEvent } from 'react';
import { ArrowRight, BookOpen, LoaderCircle } from 'lucide-react';
import { errorMessage, post } from '../api';
import type { User } from '../types';

export default function Auth({ onLogin }: { onLogin: (user: User) => void }) {
  const [register, setRegister] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setBusy(true); setError('');
    try {
      const user = await post<User>(`/auth/${register ? 'register' : 'login'}`, {
        email: form.get('email'), password: form.get('password'),
        ...(register ? { name: form.get('name') } : {}),
      });
      onLogin(user);
    } catch (err) { setError(errorMessage(err)); }
    finally { setBusy(false); }
  }
  return <main className="auth-layout">
    <section className="auth-story">
      <div className="brand"><img className="brand-mark" src="/brand.png" alt="ResearchAgent 徽章" /><span>ResearchAgent</span></div>
      <div className="auth-intro"><BookOpen size={68} strokeWidth={1.4} />
        <h1>让每一个问题，<br />都得到深入探索。</h1>
        <p>从文献检索到独立思考，<br />建立属于你的研究工作空间。</p>
      </div>
      <span className="auth-footnote">你的文档、知识与研究，始终归属于你。</span>
    </section>
    <section className="auth-form-area">
      <form className="auth-form" onSubmit={submit}>
        <h2>{register ? '创建你的研究空间' : '欢迎回来'}</h2>
        <p className="muted">{register ? '注册后，开始积累知识与探索问题。' : '登录，继续你的研究。'}</p>
        {register && <label>称呼<input name="name" autoComplete="name" required maxLength={80} placeholder="如何称呼你" /></label>}
        <label>邮箱<input name="email" type="email" autoComplete="email" required maxLength={254} placeholder="you@example.com" /></label>
        <label>密码<input name="password" type="password" autoComplete={register ? 'new-password' : 'current-password'} required minLength={register ? 10 : 1} maxLength={128} placeholder={register ? '至少 10 个字符' : '输入密码'} /></label>
        {error && <div className="notice error" role="alert">{error}</div>}
        <button className="primary auth-submit" disabled={busy}>{busy ? <LoaderCircle className="spin" size={18} /> : <>{register ? '注册并进入' : '登录工作台'}<ArrowRight size={18} /></>}</button>
        <p className="auth-switch">{register ? '已有账号？' : '还没有账号？'}<button type="button" className="text-button" onClick={() => { setRegister(!register); setError(''); }}>{register ? '立即登录' : '创建账号'}</button></p>
      </form>
    </section>
  </main>;
}
