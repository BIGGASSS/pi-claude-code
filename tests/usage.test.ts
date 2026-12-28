import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test, { type TestContext } from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { registerAutoResume } from "../src/auto-resume.ts";
import { accountReset, formatUsage, parseUsage } from "../src/usage.ts";

const now = Date.parse("2026-07-01T00:00:00Z");
const limit = (utilization: number, ms: number) => ({ utilization, resets_at: new Date(now + ms).toISOString() });

test("shows CLI percentages and local reset countdowns, without guessing missing limits", (t) => {
  t.mock.timers.enable({ apis: ["Date"], now });
  const usage = parseUsage({
    five_hour: limit(21.8, 90 * 60_000),
    seven_day: { utilization: 15, resets_at: "invalid" },
    model_scoped: [{ display_name: "Fable", ...limit(100, 10_000) }],
    spend: {
      enabled: true,
      used: { amount_minor: 350, currency: "USD", exponent: 2 },
      limit: { amount_minor: 5000, currency: "USD", exponent: 2 },
    },
  });
  const status = formatUsage(usage);
  assert.match(status, /5 hour limit: 78% available \(22% used\); resets .+ \(in 1h 30m\)/);
  assert.match(status, /Weekly limit: 85% available .*reset time unavailable/);
  assert.match(status, /Fable: 0% available/);
  assert.match(status, /Monthly spend: 93% available/);
  assert.equal(accountReset(usage), undefined);
  assert.equal(formatUsage(parseUsage(undefined)), "- 5 hour limit: unavailable\n- Weekly limit: unavailable");
});

const reason = "This request would exceed your account's rate limit. Please try again later.";
const detail = `(status 429, capture incomplete, upstream said: ${reason})`;
const failure = {
  role: "assistant", provider: "claude-code", model: "sonnet", stopReason: "error",
  errorMessage: `Claude Code account quota exceeded ${detail}`,
};

function setup(t: TestContext, probe = async (_signal?: AbortSignal) => parseUsage({
  five_hour: limit(100, Date.now() - now + 1000), seven_day: limit(100, Date.now() - now + 5000),
})) {
  t.mock.timers.enable({ apis: ["Date", "setTimeout"], now });
  const root = mkdtempSync(join(tmpdir(), "pi-claude-usage-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const ctx = {
    mode: "tui", hasUI: true, signal: new AbortController().signal, isIdle: () => true, hasPendingMessages: () => false,
    model: { provider: failure.provider, id: failure.model },
    sessionManager: { getSessionId: () => "session", getBranch: () => [{ type: "message", id: "failed" }] },
    ui: { notify() {}, setStatus() {} },
  };
  const sent: string[] = [];
  const entries: unknown[] = [];
  type Handler = (event: unknown, ctx: unknown) => unknown;
  const handlers: Record<string, Handler> = {};
  const pi = {
    events: { on(name: string, handler: Handler) { handlers[name] = handler; } },
    appendEntry(customType: string, data: unknown) { entries.push({ customType, data }); },
    on(name: string, handler: Handler) {
      handlers[name] = handler;
      return () => { delete handlers[name]; };
    },
    registerCommand(name: string, command: { handler: Handler }) { handlers[name] = command.handler; },
    sendUserMessage(text: string) { sent.push(text); },
  } as unknown as ExtensionAPI;
  const enabled = registerAutoResume(pi, join(root, "disabled"), probe);
  const emit = (name: string, event: unknown = {}) => handlers[name]?.(event, ctx);
  const command = (action: string) => emit("claude-code-auto-resume", action);
  async function settle(message: unknown = failure) {
    emit("agent_start");
    emit("agent_end", { messages: [message] });
    emit("agent_settled", { aborted: false });
    await Promise.resolve();
  }
  return { ctx, sent, entries, command, enabled, emit, settle };
}

test("only opted-in JSON workers wait and retry the rejected request before settling", async (t) => {
  const { ctx, entries, emit, sent } = setup(t);
  ctx.mode = "json";
  ctx.hasUI = false;
  ctx.isIdle = () => false;
  const message = { ...failure, diagnostics: [{ type: "claude-code.rate-limit", details: { resetsAt: now / 1000 + 2 } }] };
  const end = () => emit("agent_end", { messages: [message] });
  const boundary = () => emit("agent_before_settle", {
    entries: [], outcome: "error",
    context: { contextEntries: [{ sourceEntry: { type: "message", id: "failed", message }, messages: [message] }] },
  });
  await end();
  assert.equal(boundary(), undefined);
  assert.deepEqual(entries, []);

  emit("claude-code:worker", true);
  emit("agent_start");
  const wait = end();
  assert.deepEqual(entries, [{ customType: "claude-code-auto-resume", data: { reset: now + 2000 } }]);
  t.mock.timers.tick(1999);
  assert.equal(boundary(), undefined);
  t.mock.timers.tick(1);
  await wait;
  assert.deepEqual(emit("session_before_compact", { reason: "threshold" }), { cancel: true });
  assert.equal(emit("session_before_compact", { reason: "overflow" }), undefined);
  assert.deepEqual(boundary(), {
    entries: [{ type: "context_edit", targetId: "failed", replacement: null }], continue: true,
  });
  emit("agent_start");
  assert.equal(emit("session_before_compact", { reason: "threshold" }), undefined);
  assert.equal(boundary(), undefined);
  assert.deepEqual(sent, []);
});

test("aborting a worker cancels the wait and leaves the failure intact", async (t) => {
  const { ctx, entries, emit } = setup(t);
  const controller = new AbortController();
  Object.assign(ctx, { mode: "json", hasUI: false, signal: controller.signal });
  emit("claude-code:worker", true);
  const wait = emit("agent_end", { messages: [failure] });
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(entries.length, 1);
  controller.abort();
  await wait;
  assert.equal(emit("agent_before_settle", { outcome: "error" }), undefined);
});

test("auto-resume defaults to on and resumes once after both full windows reset", async (t) => {
  const { settle, enabled, sent, ctx } = setup(t);
  assert.equal(enabled(), true);
  await settle();
  ctx.sessionManager.getBranch = () => [{ type: "message", id: "failed" }, { type: "session_info", id: "name" }];
  t.mock.timers.tick(4999);
  assert.deepEqual(sent, []);
  t.mock.timers.tick(1);
  assert.deepEqual(sent, ["Continue where you left off."]);
  t.mock.timers.tick(60_000);
  assert.equal(sent.length, 1);
});

test("toggle off suppresses recovery until re-enabled after a 429", async (t) => {
  const { settle, command, sent, enabled } = setup(t);
  await command("");
  assert.equal(enabled(), false);
  await settle();
  t.mock.timers.tick(5000);
  assert.deepEqual(sent, []);
  await command("on");
  await Promise.resolve();
  t.mock.timers.tick(5000);
  assert.deepEqual(sent, ["Continue where you left off."]);
});

test("uses the rejected window's epoch seconds without probing and ignores expired resets", async (t) => {
  const probe = t.mock.fn(async () => parseUsage(undefined));
  const { settle, sent } = setup(t, probe);
  const message = {
    ...failure, errorMessage: `Incomplete Claude Code upstream response ${detail}`,
    diagnostics: [{ type: "claude-code.rate-limit", details: { resetsAt: now / 1000 + 2 } }],
  };
  await settle(message);
  t.mock.timers.tick(2000);
  assert.equal(sent.length, 1);
  await settle(message);
  t.mock.timers.tick(60_000);
  assert.equal(sent.length, 1);
  assert.equal(probe.mock.callCount(), 0);
});

test("cancelling an in-flight check prevents it from arming and preserves the preference", async (t) => {
  const { settle, command, sent, enabled } = setup(t);
  const pending = settle();
  await command("cancel");
  await pending;
  t.mock.timers.tick(5000);
  assert.deepEqual(sent, []);
  assert.equal(enabled(), true);
});

test("do not continue a superseded, cancelled or busy turn, or a transient 429", async (t) => {
  const { settle, emit, command, ctx, sent, enabled } = setup(t);
  for (const event of ["agent_start", "session_tree", "model_select", "session_shutdown"]) {
    await settle();
    emit(event);
    t.mock.timers.tick(5000);
  }
  await settle();
  await command("cancel");
  t.mock.timers.tick(5000);
  await settle();
  ctx.hasPendingMessages = () => true;
  t.mock.timers.tick(5000);
  ctx.hasPendingMessages = () => false;
  await settle({ ...failure, errorMessage: "Incomplete Claude Code upstream response (status 429, too many requests)" });
  t.mock.timers.tick(5000);
  await settle();
  await command("off");
  assert.equal(enabled(), false);
  t.mock.timers.tick(5000);
  assert.deepEqual(sent, []);
});
