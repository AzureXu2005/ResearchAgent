export interface User { id: string; name: string; email: string }
export interface Message { id: string; role: string; content: string; created_at?: string }
export interface Artifact { id: string; name: string; media_type: string; url?: string; preview_url?: string }
export interface Run { id: string; status: string; error?: string }
export interface Clarification { id: string; question: string; reason: string; options: string[] }
export interface Conversation {
  id: string; title: string; messages?: Message[]; artifacts?: Artifact[];
  active_run?: Run | null;
  runs?: Run[];
}
export interface Document {
  id: string; name: string; scope: 'knowledge' | 'attachment'; status: string;
  error?: string; created_at: string; chunk_count: number;
}
export interface Skill { builtin?: boolean; source_url?: string; id: string; name: string; description: string; created_at: string }
export interface Memory { source?: string; id: string; kind: string; content: string }
export interface Health { status: string; services: { model: boolean; knowledge: boolean } }
export interface ApiUsage {
  attempts?: number; successes?: number; input_tokens?: number; output_tokens?: number;
  cached_input_tokens?: number; uncached_input_tokens?: number;
  billable_requests?: number;
}
export interface RunEvent {
  type: string; seq: number; stage?: string; message?: string; text?: string;
  id?: string; name?: string; media_type?: string;
  kind?: 'agent' | 'tool'; status?: string; input?: unknown; output?: unknown;
  schema?: unknown; duration_ms?: number; timestamp?: string;
  question?: string; reason?: string; options?: string[]; answer?: string;
  phase?: 'foreground' | 'memory' | 'context'; usage?: Record<string, ApiUsage>;
}
export type Page = 'research' | 'knowledge' | 'skills' | 'memories';
