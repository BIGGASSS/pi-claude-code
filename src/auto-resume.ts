import { existsSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { AssistantMessage } from "@earendil-works/pi-ai";
import { getAgentDir, type ExtensionAPI, type ExtensionContext } from "@earendil-works/pi-coding-agent";
import { PROVIDER_ID } from "./model-catalog.ts";
import { accountReset, formatReset, readUsage } from "./usage.ts";

const COMMAND = "claude-code-auto-resume";
const ACCOUNT_LIMIT = /^(?:Claude Code account quota exceeded|Incomplete Claude Code upstream response) \(status 429, .*would exceed your account['’]s rate limit/iu;

// As in T3 Code's usageLimitRecovery, arm only the failed turn, never a
// previously expired reset. Only the preference survives a restart, not a timer.
export function registerAutoResume(pi: ExtensionAPI, disabledFile = join(getAgentDir(), `${COMMAND}.disabled`), probe = readUsage) {
  let failure: AssistantMessage | undefined;
  let pending: AbortController | undefined;
  const enabled = () => !existsSync(disabledFile);

  function cancel() {
    failure = undefined;
    pending?.abort();
    pending = undefined;
  }

  async function schedule(ctx: ExtensionContext, message: AssistantMessage) {
    if (pending || ctx.model?.provider !== PROVIDER_ID || ctx.model.id !== message.model) return;
    pending = new AbortController();
    const { signal } = pending;
    const session = ctx.sessionManager.getSessionId();
    // A rename, usage entry or thinking-level change advances the leaf without changing the turn.
    const contextId = () => ctx.sessionManager.getBranch().findLast(
      (entry) => entry.type === "message" || entry.type === "custom_message" || entry.type === "context_edit",
    )?.id;
    const turn = contextId();
    const hint = message.diagnostics?.find((d) => d.type === "claude-code.rate-limit")?.details?.resetsAt;
    const reset = typeof hint === "number" ? hint * 1000 : await probe(signal).then(accountReset, () => undefined);
    if (signal.aborted) return;
    const delay = reset === undefined ? NaN : reset - Date.now();
    // Node treats out-of-range timeouts as 1ms. Neither they nor stale data should cause a retry.
    if (reset === undefined || !(delay > 0 && delay <= 2_147_483_647)) {
      pending = undefined;
      ctx.ui.notify("Claude Code auto-resume skipped: no future usage reset reported.", "warning");
      return;
    }
    const timer = setTimeout(() => {
      cancel();
      if (!enabled() || !ctx.isIdle() || ctx.hasPendingMessages() || ctx.model?.provider !== PROVIDER_ID ||
          ctx.model.id !== message.model || ctx.sessionManager.getSessionId() !== session ||
          contextId() !== turn) return;
      pi.sendUserMessage("Continue where you left off.");
    }, delay);
    timer.unref();
    signal.addEventListener("abort", () => {
      clearTimeout(timer);
      ctx.ui.setStatus(COMMAND, undefined);
    }, { once: true });
    const action = `/${COMMAND} cancel`;
    ctx.ui.setStatus(COMMAND, `Claude Code resumes ${new Date(reset).toLocaleString()} · ${action}`);
    ctx.ui.notify(`Claude Code resumes ${formatReset(reset)} · ${action}`, "info");
  }

  pi.on("agent_start", cancel);
  pi.on("model_select", cancel);
  pi.on("session_tree", cancel);
  pi.on("session_compact", cancel);
  pi.on("session_shutdown", cancel);
  pi.on("agent_end", (event) => {
    const last = event.messages.at(-1);
    failure = last?.role === "assistant" && last.provider === PROVIDER_ID && last.stopReason === "error" &&
      ACCOUNT_LIMIT.test(last.errorMessage ?? "") ? last : undefined;
  });
  pi.on("agent_settled", (event, ctx) => {
    if (event.aborted || !ctx.hasUI) return cancel();
    if (!failure) return;
    if (enabled()) void schedule(ctx, failure);
    else ctx.ui.notify(`Auto-resume is off. Use /${COMMAND} on to resume after reset.`, "info");
  });

  pi.registerCommand(COMMAND, {
    description: "Toggle Claude Code auto-resume after usage resets (on, off, toggle, cancel)",
    handler: async (args, ctx) => {
      const action = args.trim() || "toggle";
      if (action === "cancel") {
        ctx.ui.notify(pending ? "Claude Code auto-resume cancelled." : "No Claude Code auto-resume pending.", "info");
        cancel();
        return;
      }
      if (!["on", "off", "toggle"].includes(action)) {
        ctx.ui.notify(`Usage: /${COMMAND} [on|off|toggle|cancel]`, "warning");
        return;
      }
      const on = action === "toggle" ? !enabled() : action === "on";
      if (on) rmSync(disabledFile, { force: true });
      else {
        cancel();
        writeFileSync(disabledFile, "", { flag: "a", mode: 0o600 });
      }
      ctx.ui.notify(`Claude Code auto-resume ${on ? "on" : "off"}.`, "info");
      if (on && failure && ctx.isIdle()) void schedule(ctx, failure);
    },
  });
  return enabled;
}
