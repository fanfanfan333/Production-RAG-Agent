import {
  getStreamApiBase,
  ApiError,
  getStoredToken,
  clearStoredToken,
} from "@/lib/api/client";
import {
  normalizeCitationCheck,
  normalizeEvidence,
  normalizeGeneratedDocument,
  normalizeMultimodal,
  normalizeOutputGuard,
  normalizeSources,
} from "@/lib/api/normalize";
import type {
  AnswerStatusInfo,
  CitationCheckInfo,
  EvidenceInfo,
  GeneratedDocumentInfo,
  MultimodalInfo,
  QuerySource,
} from "@/lib/types";

export type QueryMode =
  | "rag"
  | "doc_relations"
  | "list_documents"
  | "document_summary"
  | "general_chat"
  | "knowledge_qa"
  | "document_agent";

/** Query Router 的判定结果（架构图 Query Router 节点）。 */
export interface RouteInfo {
  intent: string;
  reason: string;
}

/** Retrieval Grader 的判定结果（架构图 Retrieval Grader 节点）。 */
export interface GradeInfo {
  good: boolean;
  retry: number;
  reason: string;
}

/**
 * Output Guard（问题3+问题4）的审计信号.
 *
 * - `citations_removed`      —— 被剔除的越界 [Source N] 编号
 * - `leaked_phrases`         —— 命中的系统提示词泄露模式数
 * - `hallucination_phrases`  —— 闲聊分支命中的幻觉措辞模式数
 * - `tool_attempt_phrases`   —— 命中的工具/网络调用意图模式数
 */
export interface OutputGuardInfo {
  changed: boolean;
  citations_removed: number[];
  leaked_phrases: number;
  hallucination_phrases: number;
  tool_attempt_phrases: number;
  /**
   * 净化后的完整答案（changed=true 时后端回传）。
   * token 已实时流出无法撤回，前端应用它替换已渲染的正文，
   * 保证「用户看到的 == 后端落库的」。
   */
  sanitized_answer?: string;
}

export interface StreamQueryOptions {
  retrievalStrategy?: "hybrid" | "hybrid_graph";
  onGraphRetrieval?: (info: { notice: string; paths: { subject: string; predicate: string; object: string; document_id: string; chunk_index: number; evidence: string }[] }) => void;
  query: string;
  collectionId?: string | null;
  conversationId?: string | null;
  /** "doc_relations" enables the cross-document relation pipeline (问题1). */
  mode?: QueryMode;
  signal?: AbortSignal;
  onToken: (token: string) => void;
  onThinking?: (delta: string) => void;
  onSources: (sources: QuerySource[]) => void;
  onDone: (conversationId?: string) => void;
  onError: (error: Error) => void;
  /** 可选：Query Router 判定结果（用于展示"识别为文档总结/闲聊"等状态）。 */
  onRoute?: (info: RouteInfo) => void;
  /** 可选：Retrieval Grader 判定结果（用于展示"证据不足，正在重试"）。 */
  onGrade?: (info: GradeInfo) => void;
  /** 可选：Output Guard 审计信号（问题3+4，提示"已合规校验/命中 X 条"）。 */
  onOutputGuard?: (info: OutputGuardInfo) => void;
  /** 可选：Evidence Gate 判定（证据是否足够；不足时后端已直接拒答）。 */
  onEvidence?: (info: EvidenceInfo) => void;
  /** 可选：Citation Verifier 五项校验结论（引用存在/位置/支持/数字/日期）。 */
  onCitationCheck?: (info: CitationCheckInfo) => void;
  /** 可选：multimodal_context 节点统计（图文分流 / Vision 使用情况）。 */
  onMultimodal?: (info: MultimodalInfo) => void;
  /** 可选：Document Agent 生成的 Word 文档（附下载地址）。 */
  onDocument?: (info: GeneratedDocumentInfo) => void;
  /** 可选：答复性质（拒答 / 正常）—— 用于修正"拒答却显示引用来源"。 */
  onAnswerStatus?: (info: AnswerStatusInfo) => void;
}

/** Map a doc_digests SSE event entry to the shared QuerySource shape. */
function normalizeDigest(raw: Record<string, unknown>): QuerySource {
  const pageCount = Number(raw.page_count ?? 0);
  return {
    documentId: raw.document_id ? String(raw.document_id) : undefined,
    documentName: raw.filename ? String(raw.filename) : "未知文档",
    chunkText: typeof raw.digest === "string" ? raw.digest : undefined,
    pages: pageCount > 0 ? pageCount : undefined,
  };
}

type SseHandler = Pick<
  StreamQueryOptions,
  | "onToken"
  | "onThinking"
  | "onSources"
  | "onDone"
  | "onError"
  | "onRoute"
  | "onGrade"
  | "onOutputGuard"
  | "onEvidence"
  | "onCitationCheck"
  | "onMultimodal"
  | "onDocument"
  | "onAnswerStatus"
  | "onGraphRetrieval"
>;

/** Dispatch one data line; only an explicit success or error terminates the turn. */
function dispatchSseData(data: string, handlers: SseHandler): boolean {
  if (data === "[DONE]") {
    handlers.onDone();
    return true;
  }
  let message: unknown;
  try {
    message = JSON.parse(data);
  } catch {
    throw new ApiError(502, "收到无效的回答数据，请重试");
  }
  if (!message || typeof message !== "object" || Array.isArray(message)) {
    throw new ApiError(502, "收到无效的回答数据，请重试");
  }
  const parsed = message as Record<string, unknown>;
  const type = String(parsed.type ?? parsed.event ?? "");

  // Query Router 判定结果（新增事件；旧后端不会发，忽略即可）
  if (type === "intent") {
    handlers.onRoute?.({
      intent: String(parsed.intent ?? ""),
      reason: String(parsed.reason ?? ""),
    });
    return false;
  }
  // Retrieval Grader 判定结果：good=false 表示正在改写重试
  if (type === "grade") {
    handlers.onGrade?.({
      good: parsed.good === true,
      retry: Number(parsed.retry ?? 0),
      reason: String(parsed.reason ?? ""),
    });
    return false;
  }
  // Output Guard 审计信号（问题3+问题4）
  // 归一化实现与"历史回放"共用（见 lib/api/normalize.ts）：数组 → 条数
  // 的换算以前只写在这里，重新打开历史会话时徽标就显示不出来了。
  if (type === "output_guard") {
    const guard = normalizeOutputGuard(parsed);
    if (guard) handlers.onOutputGuard?.(guard);
    return false;
  }
  if (type === "graph_retrieval") {
    handlers.onGraphRetrieval?.({notice: String(parsed.notice ?? ""), paths: Array.isArray(parsed.paths) ? parsed.paths : []});
    return false;
  }
  if (type === "multimodal") {
    const info = normalizeMultimodal(parsed);
    if (info) handlers.onMultimodal?.(info);
    return false;
  }
  if (type === "document") {
    const info = normalizeGeneratedDocument(parsed.document);
    if (info) handlers.onDocument?.(info);
    return false;
  }
  if (type === "sources" || parsed.sources) {
    handlers.onSources(normalizeSources(parsed.sources ?? parsed.data));
    return false;
  }
  // Evidence Gate 判定（证据形态是否足以作答；不足时后端已直接拒答）
  if (type === "evidence") {
    const evidence = normalizeEvidence(parsed);
    if (evidence) handlers.onEvidence?.(evidence);
    return false;
  }
  // Citation Verifier 五项校验结论
  if (type === "citation_check") {
    const check = normalizeCitationCheck(parsed);
    if (check) handlers.onCitationCheck?.(check);
    return false;
  }
  // Cross-document relation analysis (问题1): per-document digests
  if (type === "doc_digests") {
    const docs = Array.isArray(parsed.documents) ? parsed.documents : [];
    handlers.onSources(
      (docs as Record<string, unknown>[]).map(normalizeDigest)
    );
    return false;
  }
  if (type === "thinking_delta") {
    handlers.onThinking?.(String(parsed.content ?? ""));
    return false;
  }
  // 答复性质（拒答 / 正常）—— 修正"拒答却挂着引用来源"的矛盾展示
  if (type === "answer_status") {
    handlers.onAnswerStatus?.({
      refused: Boolean(parsed.refused ?? false),
      sourcesUsed: Boolean(parsed.sources_used ?? true),
      note: parsed.note ? String(parsed.note) : undefined,
    });
    return false;
  }
  if (type === "error") {
    handlers.onError(
      new Error(String(parsed.message ?? parsed.content ?? "").trim() || "生成失败，请重试")
    );
    return true;
  }
  if (type === "done") {
    handlers.onDone(
      parsed.conversation_id ? String(parsed.conversation_id) : undefined
    );
    return true;
  }

  const token = String(
    parsed.content ??
      parsed.token ??
      parsed.text ??
      parsed.delta ??
      (type === "token" ? parsed.data : "") ??
      ""
  );
  if (token) handlers.onToken(token);
  return false;
}

export async function streamQuery(options: StreamQueryOptions): Promise<void> {
  // Default to the same-origin Next.js proxy; an explicit backend URL can bypass it.
  const base = getStreamApiBase();
  const token = getStoredToken();

  let res: Response;
  try {
    res = await fetch(`${base}/query`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: JSON.stringify({
        query: options.query,
        collection_id: options.collectionId ?? undefined,
        conversation_id: options.conversationId ?? undefined,
        mode: options.mode ?? undefined,
        retrieval_strategy: options.retrievalStrategy ?? "hybrid",
        stream: true,
      }),
      signal: options.signal,
    });
  } catch (err) {
    if ((err as Error).name === "AbortError") throw err;
    throw new ApiError(0, "无法连接服务器，请确认后端服务已启动");
  }

  if (options.signal?.aborted) {
    void res.body?.cancel().catch(() => {});
    return;
  }
  if (res.status === 401) {
    clearStoredToken();
    if (typeof window !== "undefined" && window.location.pathname !== "/login") {
      window.location.href = "/login";
    }
    throw new ApiError(401, "登录已过期，请重新登录");
  }
  if (res.status === 429) {
    throw new ApiError(429, "提问太频繁了，请稍后再试");
  }
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new ApiError(res.status, text || res.statusText || "请求失败");
  }

  const contentType = res.headers.get("content-type") ?? "";

  // 非流式回退：后端直接返回 JSON（理论上不会发生，保留兜底）
  if (!contentType.includes("text/event-stream")) {
    const json = (await res.json()) as Record<string, unknown>;
    if (options.signal?.aborted) return;
    if (json.sources) {
      options.onSources(normalizeSources(json.sources));
    }
    const answer = String(json.answer ?? json.response ?? json.content ?? "");
    if (answer) options.onToken(answer);
    options.onDone();
    return;
  }

  if (!res.body) throw new ApiError(500, "浏览器不支持流式读取");

  // ── 流式主路径：逐行解析 SSE ─────────────────────────────────────────────
  // 不依赖事件间空行的成组切分，任何一行到达立即处理 —— token 即到即渲染。
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let terminal = false;
  let reachedEOF = false;
  const handleLine = (rawLine: string) => {
    if (!rawLine.startsWith("data:")) return;
    const data = rawLine.slice(5).trim();
    if (data) terminal = dispatchSseData(data, options);
  };

  try {
    while (!terminal && !options.signal?.aborted) {
      const { done, value } = await reader.read();
      if (options.signal?.aborted) return;
      if (done) {
        reachedEOF = true;
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      let newlineIdx: number;
      while (!terminal && !options.signal?.aborted && (newlineIdx = buffer.indexOf("\n")) !== -1) {
        const line = buffer.slice(0, newlineIdx);
        buffer = buffer.slice(newlineIdx + 1);
        handleLine(line);
      }
    }
    if (reachedEOF && !terminal && !options.signal?.aborted) {
      buffer += decoder.decode();
      if (buffer.trim()) handleLine(buffer);
    }
  } catch (err) {
    if (options.signal?.aborted || (err as Error).name === "AbortError") return;
    throw err;
  } finally {
    if (!reachedEOF) void reader.cancel().catch(() => {});
    reader.releaseLock();
  }

  if (!terminal && !options.signal?.aborted) {
    throw new ApiError(502, "回答连接中断，当前内容可能不完整，请重试");
  }
}
