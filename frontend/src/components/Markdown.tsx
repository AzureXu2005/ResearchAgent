import { memo } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import 'katex/dist/katex.min.css';

const plugins = [remarkGfm, remarkMath];
const rehypePlugins = [rehypeKatex];

export default memo(function Markdown({ text }: { text: string }) {
  return <div className="markdown"><ReactMarkdown remarkPlugins={plugins}
    rehypePlugins={rehypePlugins} skipHtml components={{
      a: ({ children, href }) => <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>,
      // Remote images could disclose a reader's IP to an untrusted source.
      img: ({ alt }) => <span className="muted">[图片：{alt || '请查看原文'}]</span>,
    }}>{text}</ReactMarkdown></div>;
});
