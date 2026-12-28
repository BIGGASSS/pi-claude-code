import { stat } from "node:fs/promises";
import { isAbsolute } from "node:path";
import {
  appendAssistantMessageDiagnostic,
  calculateCost,
  collapseSystemMessages,
  createAssistantMessageEventStream,
  getCurrentSystemMessage,
  getCurrentSystemPrompt,
  getCurrentTools,
  getInitialSystemMessage,
  getSystemMessageText,
  isContextOverflow,
  isRetryableAssistantError,
  type AssistantMessage,
  type AssistantMessageEventStream,
  type Model,
  type SimpleStreamOptions,
  type StopReason,
  type ThinkingContent,
  type ToolCall,
  type TranscriptContext,
} from "@earendil-works/pi-ai";
import { describeUsageCreditsRejection } from "./billing.ts";
import { ClaudeQuotaError, runClaudeRequest } from "./claude-cli.ts";
import { nativeModel, supportsNativeToolChanges } from "./model-catalog.ts";
import { forwardRateLimit } from "./rate-limit.ts";
import type { AnthropicStreamEvent, NativeContentBlock, NativeMessage, NativeUsage, StopDetails } from "./native-types.ts";
import {
  buildExtraBody,
  getInitialSystemMessages,
  makeReplayDiagnostic,
  NATIVE_TOOL_CHANGES_BETA,
  prepareFrames,
  prepareMessages,
  prepareNativeTranscript,
  coerceStringifiedArguments,
  prepareTools,
  canonicalizeToolUseNames,
  resolveToolName,
} from "./transcript.ts";

interface IndexedText {
  type: "text";
  text: string;
  nativeIndex: number;
}

interface IndexedThinking extends ThinkingContent {
  nativeIndex: number;
}

interface IndexedToolCall extends ToolCall {
  nativeIndex: number;
  partialJson: string;
}

type IndexedBlock = IndexedText | IndexedThinking | IndexedToolCall;

function emptyUsage(): AssistantMessage["usage"] {
  return {
    input: 0,
    output: 0,
    cacheRead: 0,
    cacheWrite: 0,
    totalTokens: 0,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
  };
}

const BASE_REFUSAL_MESSAGE = "The model refused to complete the request";

function trimNonEmpty(value: unknown): string {
  return typeof value === "string" ? value.trim() : "";
}

function isSafeRefusalMessage(errorMessage: string): boolean {
  const candidate = { stopReason: "error", errorMessage } as AssistantMessage;
  return !isRetryableAssistantError(candidate) && !isContextOverflow(candidate);
}

function refusalMessage(details?: StopDetails | null): string {
  const category = trimNonEmpty(details?.category);
  const explanation = trimNonEmpty(details?.explanation);
  const withCategory = category ? `${BASE_REFUSAL_MESSAGE} [${category}]` : BASE_REFUSAL_MESSAGE;
  const base = category && isSafeRefusalMessage(withCategory) ? withCategory : BASE_REFUSAL_MESSAGE;
  if (explanation) {
    const full = `${base}: ${explanation}`;
    if (isSafeRefusalMessage(full)) return full;
  }
  return base;
}

function mapStopReason(reason: string | null | undefined, details?: StopDetails | null): {
  stopReason: StopReason;
  errorMessage?: string;
} {
  switch (reason) {
    case "end_turn":
    case "pause_turn":
    case "stop_sequence":
      return { stopReason: "stop" };
    case "max_tokens":
    case "model_context_window_exceeded":
      return { stopReason: "length" };
    case "tool_use":
      return { stopReason: "toolUse" };
    case "refusal":
      return { stopReason: "error", errorMessage: refusalMessage(details) };
    case "sensitive":
      return { stopReason: "error", errorMessage: "Provider stopped with: sensitive" };
    default:
      return { stopReason: "error", errorMessage: `Unhandled Claude Code stop reason: ${reason ?? "missing"}` };
  }
}

function parseArguments(raw: string, fallback: ToolCall["arguments"]): ToolCall["arguments"] {
  if (!raw.trim()) return fallback;
  try {
    const parsed = JSON.parse(raw) as unknown;
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? (parsed as ToolCall["arguments"]) : fallback;
  } catch {
    return fallback;
  }
}

function updateUsage(output: AssistantMessage, model: Model<any>, usage: Partial<NativeUsage> | undefined): void {
  if (!usage) return;
  if (typeof usage.input_tokens === "number") output.usage.input = usage.input_tokens;
  if (typeof usage.output_tokens === "number") output.usage.output = usage.output_tokens;
  if (typeof usage.cache_read_input_tokens === "number") output.usage.cacheRead = usage.cache_read_input_tokens;
  if (typeof usage.cache_creation_input_tokens === "number") output.usage.cacheWrite = usage.cache_creation_input_tokens;
  const oneHour = usage.cache_creation?.ephemeral_1h_input_tokens;
  if (typeof oneHour === "number") output.usage.cacheWrite1h = oneHour;
  const thinking = usage.output_tokens_details?.thinking_tokens;
  if (typeof thinking === "number") output.usage.reasoning = thinking;
  output.usage.totalTokens =
    output.usage.input + output.usage.output + output.usage.cacheRead + output.usage.cacheWrite;
  calculateCost(model, output.usage);
}

function comparableContent(content: AssistantMessage["content"]): unknown[] {
  return content.map((block) => {
    if (block.type === "text") return { type: "text", text: block.text };
    if (block.type === "thinking") {
      return {
        type: "thinking",
        thinking: block.thinking,
        thinkingSignature: block.thinkingSignature,
        redacted: block.redacted,
      };
    }
    return { type: "toolCall", id: block.id, name: block.name, arguments: block.arguments };
  });
}

type ToolSchemas = ReadonlyMap<string, Record<string, unknown>>;

type PiNames = ReadonlyMap<string, string>;

function piToolName(nativeName: string, piNames: PiNames): string {
  const { name } = resolveToolName(nativeName, piNames);
  return piNames.get(name) ?? name;
}

function nativeContent(content: NativeContentBlock[], schemas: ToolSchemas, piNames: PiNames): AssistantMessage["content"] {
  const converted: AssistantMessage["content"] = [];
  for (const block of content) {
    if (block.type === "text") {
      converted.push({ type: "text", text: block.text });
    } else if (block.type === "thinking") {
      converted.push({
        type: "thinking",
        thinking: block.thinking,
        thinkingSignature: block.signature,
      });
    } else if (block.type === "redacted_thinking") {
      converted.push({
        type: "thinking",
        thinking: "[Reasoning redacted]",
        thinkingSignature: block.data,
        redacted: true,
      });
    } else if (block.type === "tool_use") {
      const name = piToolName(block.name, piNames);
      converted.push({ type: "toolCall", id: block.id, name, arguments: coerceStringifiedArguments(block.input, schemas.get(name)) as never });
    }
  }
  return converted;
}

function fallbackIterationModel(usage: Partial<NativeUsage> | undefined): string | undefined {
  const entry = Array.isArray(usage?.iterations)
    ? usage.iterations.findLast((item) => item?.type === "fallback_message" && typeof item.model === "string" && item.model.trim())
    : undefined;
  return entry?.model?.trim() || undefined;
}

class EventTranslator {
  private readonly nativeToContent = new Map<number, number>();
  private sawContentEvent = false;
  private stopDetails?: StopDetails;

  constructor(
    private readonly model: Model<any>,
    private readonly output: AssistantMessage,
    private readonly stream: AssistantMessageEventStream,
    private readonly schemas: ToolSchemas,
    private readonly piNames: PiNames,
  ) {}

  event(event: AnthropicStreamEvent): void {
    switch (event.type) {
      case "message_start":
        if (event.message.id) this.output.responseId = event.message.id;
        if (event.message.model && event.message.model !== this.model.id) this.output.responseModel = event.message.model;
        updateUsage(this.output, this.model, event.message.usage);
        break;
      case "content_block_start":
        this.startBlock(event.index, event.content_block);
        break;
      case "content_block_delta":
        this.delta(event.index, event.delta);
        break;
      case "content_block_stop":
        this.stopBlock(event.index);
        break;
      case "message_delta": {
        this.applyFallbackModel(event.usage);
        if (event.delta.stop_details) this.stopDetails = event.delta.stop_details;
        if (event.delta.stop_reason) {
          this.output.rawStopReason = event.delta.stop_reason;
          const mapped = mapStopReason(event.delta.stop_reason, this.stopDetails);
          this.output.stopReason = mapped.stopReason;
          this.output.errorMessage = mapped.errorMessage;
        }
        updateUsage(this.output, this.model, event.usage);
        break;
      }
    }
  }

  finish(
    message: NativeMessage,
    usage: NativeUsage,
    initialSystemMessages?: unknown[],
  ): void {
    canonicalizeToolUseNames(message, this.piNames);
    const authoritative = nativeContent(message.content, this.schemas, this.piNames);
    if (!this.sawContentEvent) {
      this.emitComplete(authoritative);
    } else if (JSON.stringify(comparableContent(this.output.content)) !== JSON.stringify(comparableContent(authoritative))) {
      throw new Error("Claude Code final response differs from its incremental stream");
    }

    if (message.id) this.output.responseId = message.id;
    this.applyFallbackModel(usage);
    updateUsage(this.output, this.model, usage);
    this.output.rawStopReason = message.stop_reason ?? undefined;
    const mapped = mapStopReason(message.stop_reason, message.stop_details ?? this.stopDetails);
    this.output.stopReason = mapped.stopReason;
    this.output.errorMessage = mapped.errorMessage;
    this.output.diagnostics = [
      ...(this.output.diagnostics ?? []),
      makeReplayDiagnostic(message, this.output, initialSystemMessages) as never,
    ];
  }

  private applyFallbackModel(usage: Partial<NativeUsage> | undefined): void {
    const fallbackModel = fallbackIterationModel(usage);
    if (fallbackModel) {
      this.output.responseModel = fallbackModel !== this.model.id ? fallbackModel : undefined;
    }
  }

  private startBlock(nativeIndex: number, native: NativeContentBlock): void {
    this.sawContentEvent = true;
    const contentIndex = this.output.content.length;
    this.nativeToContent.set(nativeIndex, contentIndex);
    if (native.type === "text") {
      this.output.content.push({ type: "text", text: native.text ?? "", nativeIndex } as IndexedText);
      this.stream.push({ type: "text_start", contentIndex, partial: this.output });
    } else if (native.type === "thinking") {
      this.output.content.push({
        type: "thinking",
        thinking: native.thinking ?? "",
        thinkingSignature: native.signature ?? "",
        nativeIndex,
      } as IndexedThinking);
      this.stream.push({ type: "thinking_start", contentIndex, partial: this.output });
    } else if (native.type === "redacted_thinking") {
      this.output.content.push({
        type: "thinking",
        thinking: "[Reasoning redacted]",
        thinkingSignature: native.data,
        redacted: true,
        nativeIndex,
      } as IndexedThinking);
      this.stream.push({ type: "thinking_start", contentIndex, partial: this.output });
    } else if (native.type === "tool_use") {
      this.output.content.push({
        type: "toolCall",
        id: native.id,
        name: piToolName(native.name, this.piNames),
        arguments: (native.input ?? {}) as ToolCall["arguments"],
        nativeIndex,
        partialJson: "",
      } as IndexedToolCall);
      this.stream.push({ type: "toolcall_start", contentIndex, partial: this.output });
    }
  }

  private delta(nativeIndex: number, delta: Extract<AnthropicStreamEvent, { type: "content_block_delta" }>["delta"]): void {
    const contentIndex = this.nativeToContent.get(nativeIndex);
    if (contentIndex === undefined) return;
    const block = this.output.content[contentIndex] as IndexedBlock | undefined;
    if (!block) return;

    if (delta.type === "text_delta" && block.type === "text") {
      block.text += delta.text;
      this.stream.push({ type: "text_delta", contentIndex, delta: delta.text, partial: this.output });
    } else if (delta.type === "thinking_delta" && block.type === "thinking") {
      block.thinking += delta.thinking;
      this.stream.push({ type: "thinking_delta", contentIndex, delta: delta.thinking, partial: this.output });
    } else if (delta.type === "signature_delta" && block.type === "thinking") {
      block.thinkingSignature = (block.thinkingSignature ?? "") + delta.signature;
    } else if (delta.type === "input_json_delta" && block.type === "toolCall") {
      block.partialJson += delta.partial_json;
      block.arguments = parseArguments(block.partialJson, block.arguments);
      this.stream.push({ type: "toolcall_delta", contentIndex, delta: delta.partial_json, partial: this.output });
    }
  }

  private stopBlock(nativeIndex: number): void {
    const contentIndex = this.nativeToContent.get(nativeIndex);
    if (contentIndex === undefined) return;
    const block = this.output.content[contentIndex] as IndexedBlock | undefined;
    if (!block) return;
    delete (block as Partial<IndexedBlock>).nativeIndex;
    if (block.type === "text") {
      this.stream.push({ type: "text_end", contentIndex, content: block.text, partial: this.output });
    } else if (block.type === "thinking") {
      this.stream.push({ type: "thinking_end", contentIndex, content: block.thinking, partial: this.output });
    } else {
      block.arguments = coerceStringifiedArguments(
        parseArguments(block.partialJson, block.arguments),
        this.schemas.get(block.name),
      );
      delete (block as Partial<IndexedToolCall>).partialJson;
      this.stream.push({ type: "toolcall_end", contentIndex, toolCall: block, partial: this.output });
    }
  }

  private emitComplete(content: AssistantMessage["content"]): void {
    for (const source of content) {
      const contentIndex = this.output.content.length;
      if (source.type === "text") {
        this.output.content.push({ ...source });
        this.stream.push({ type: "text_start", contentIndex, partial: this.output });
        if (source.text) this.stream.push({ type: "text_delta", contentIndex, delta: source.text, partial: this.output });
        this.stream.push({ type: "text_end", contentIndex, content: source.text, partial: this.output });
      } else if (source.type === "thinking") {
        this.output.content.push({ ...source });
        this.stream.push({ type: "thinking_start", contentIndex, partial: this.output });
        if (source.thinking && !source.redacted) {
          this.stream.push({ type: "thinking_delta", contentIndex, delta: source.thinking, partial: this.output });
        }
        this.stream.push({ type: "thinking_end", contentIndex, content: source.thinking, partial: this.output });
      } else {
        this.output.content.push({ ...source });
        this.stream.push({ type: "toolcall_start", contentIndex, partial: this.output });
        const json = JSON.stringify(source.arguments);
        if (json) this.stream.push({ type: "toolcall_delta", contentIndex, delta: json, partial: this.output });
        this.stream.push({ type: "toolcall_end", contentIndex, toolCall: source, partial: this.output });
      }
    }
  }
}

function stripInternalBlockFields(content: AssistantMessage["content"]): void {
  for (const block of content) {
    delete (block as Partial<IndexedBlock>).nativeIndex;
    delete (block as Partial<IndexedToolCall>).partialJson;
  }
}

export function normalizeError(error: unknown): string {
  const message = error instanceof Error ? error.message : String(error);
  const usageCredits = describeUsageCreditsRejection(message);
  if (usageCredits) return usageCredits;
  if (/prompt is too long|context(?:_| )length|context window exceeded|too many input tokens/iu.test(message)) {
    return `context_length_exceeded: ${message}`;
  }
  return message;
}

const CWD_SECTION = /^<cwd>\n([^\n]+)\n<\/cwd>$/u;

interface SessionCwd {
  cwd: string;
  /** Set when the session named a cwd that could not be used. */
  rejected?: { cwd: string; reason: "not-absolute" | "not-a-directory" };
}

/**
 * Pi passes no cwd to providers, but its structured system prompt carries the
 * session cwd as the `cwd` section. Read that section by name, not by searching
 * the rendered prompt, so project instructions or extension sections that
 * contain `<cwd>` text cannot redirect Claude Code.
 */
async function resolveSessionCwd(messages: TranscriptContext["messages"]): Promise<SessionCwd> {
  const section = getCurrentSystemMessage(messages)?.sections?.cwd;
  const requested = section ? CWD_SECTION.exec(section)?.[1] : undefined;
  if (requested === undefined) return { cwd: process.cwd() };
  if (!isAbsolute(requested)) {
    return { cwd: process.cwd(), rejected: { cwd: requested, reason: "not-absolute" } };
  }
  const isDirectory = await stat(requested).then(
    (stats) => stats.isDirectory(),
    () => false,
  );
  if (!isDirectory) {
    return { cwd: process.cwd(), rejected: { cwd: requested, reason: "not-a-directory" } };
  }
  return { cwd: requested };
}

export function streamClaudeCode(
  model: Model<any>,
  sourceContext: TranscriptContext,
  options?: SimpleStreamOptions,
): AssistantMessageEventStream {
  const stream = createAssistantMessageEventStream();
  const output: AssistantMessage = {
    role: "assistant",
    content: [],
    api: model.api,
    provider: model.provider,
    model: model.id,
    usage: emptyUsage(),
    stopReason: "pending",
    timestamp: Date.now(),
  };

  void (async () => {
    try {
      const context = { ...sourceContext, messages: prepareMessages(sourceContext.messages, model) };
      const nativeTranscript = prepareNativeTranscript(
        context.messages,
        supportsNativeToolChanges(model.id),
      );
      const transcript = nativeTranscript ? context : collapseSystemMessages(context);
      const initialSystem = getInitialSystemMessage(transcript.messages);
      const systemPrompt = nativeTranscript
        ? initialSystem
          ? getSystemMessageText(initialSystem)
          : ""
        : getCurrentSystemPrompt(transcript.messages);
      const tools = getCurrentTools(transcript.messages);
      const frames = prepareFrames(transcript.messages);
      const initialSystemMessages = getInitialSystemMessages(transcript.messages);
      const preparedTools = prepareTools(tools);
      // Claude Code otherwise caps output at its own default, far below the model's limit.
      const maxTokens = options?.maxTokens ?? (model.maxTokens > 0 ? model.maxTokens : undefined);
      const extraBody = buildExtraBody(
        model.id,
        nativeTranscript?.requestTools ?? preparedTools.nativeTools,
        { ...options, maxTokens },
      );
      const translator = new EventTranslator(
        model,
        output,
        stream,
        new Map(preparedTools.manifest.map((entry) => [preparedTools.piNames.get(entry.name)!, entry.inputSchema])),
        preparedTools.piNames,
      );

      const sessionCwd = await resolveSessionCwd(sourceContext.messages);
      if (sessionCwd.rejected) {
        appendAssistantMessageDiagnostic(output, {
          type: "claude-code.cwd-fallback",
          timestamp: Date.now(),
          details: { ...sessionCwd.rejected, fallback: sessionCwd.cwd },
        });
      }

      stream.push({ type: "start", partial: output });
      const response = await runClaudeRequest({
        model: nativeModel(model.id),
        cwd: sessionCwd.cwd,
        frames,
        systemPrompt,
        manifest: preparedTools.manifest,
        extraBody,
        signal: options?.signal,
        timeoutMs: options?.timeoutMs,
        env: options?.env,
        initialSystemMessages,
        nativeSystemInjections: nativeTranscript?.systemInjections,
        betas: nativeTranscript ? [NATIVE_TOOL_CHANGES_BETA] : undefined,
        sessionId: options?.cacheRetention === "none" ? undefined : options?.sessionId,
        onRateLimit: options?.onResponse
          ? (info) => forwardRateLimit(info, (response) => options.onResponse!(response, model))
          : undefined,
        onEvent: (event) => translator.event(event),
      });
      translator.finish(response.message, response.usage, response.initialSystemMessages);
      output.providerThinkingLevel = options?.reasoning;
      output.diagnostics = [
        ...(output.diagnostics ?? []),
        {
          type: "claude-code.turn-relay",
          timestamp: Date.now(),
          details: response.relay as never,
        },
        ...(response.rateLimit
          ? [
              {
                type: "claude-code.rate-limit",
                timestamp: Date.now(),
                details: response.rateLimit as never,
              },
            ]
          : []),
      ];

      if (output.stopReason === "error" && output.rawStopReason === "refusal" && !options?.signal?.aborted) {
        stripInternalBlockFields(output.content);
        stream.push({ type: "error", reason: "error", error: output });
        stream.end();
        return;
      }
      if (output.stopReason === "error" || output.stopReason === "aborted" || output.stopReason === "pending") {
        throw new Error(output.errorMessage || `Claude Code ended with ${output.stopReason}`);
      }
      stream.push({ type: "done", reason: output.stopReason, message: output });
      stream.end();
    } catch (error) {
      output.stopReason = options?.signal?.aborted ? "aborted" : "error";
      output.errorMessage = normalizeError(error);
      if (error instanceof ClaudeQuotaError && typeof error.resetsAt === "number") {
        appendAssistantMessageDiagnostic(output, {
          type: "claude-code.rate-limit",
          timestamp: Date.now(),
          details: { status: "rejected", resetsAt: error.resetsAt },
        });
      }
      stripInternalBlockFields(output.content);
      stream.push({ type: "error", reason: output.stopReason, error: output });
      stream.end();
    }
  })();

  return stream;
}
