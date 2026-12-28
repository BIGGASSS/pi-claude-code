import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { registerAutoResume } from "./auto-resume.ts";
import { formatUsage, parseUsage, readUsage } from "./usage.ts";
import { getClaudeStatus } from "./claude-cli.ts";
import { modelSwitchKey, PROVIDER_ID, substitutedModel } from "./model-catalog.ts";
import { claudeCodeEnv, createClaudeCodeProvider, revalidateClaudeStatus } from "./provider.ts";

export default function claudeCodeExtension(pi: ExtensionAPI): void {
  pi.registerProvider(createClaudeCodeProvider());

  // Startup answered the auth check from the saved login status. Check for real
  // in the background and, if the status changed, have Pi check the provider
  // again so its models appear or disappear without a restart.
  pi.on("session_start", (_event, ctx) => {
    void revalidateClaudeStatus()
      .then((changed) =>
        changed ? ctx.modelRegistry.refresh({ providers: [PROVIDER_ID], allowNetwork: false }) : undefined,
      )
      .catch(() => {});
  });

  const autoResume = registerAutoResume(pi);

  let announced: string | undefined;
  const resetAnnounced = () => {
    announced = undefined;
  };
  pi.on("session_start", resetAnnounced);
  pi.on("session_tree", resetAnnounced);
  pi.on("model_select", resetAnnounced);
  pi.on("message_end", (event, ctx) => {
    const { message } = event;
    if (message.role !== "assistant" || message.provider !== PROVIDER_ID) return;
    if (message.stopReason === "aborted") return;
    if (message.stopReason === "error" && !message.responseModel && !message.responseId) return;
    const served = substitutedModel(message.model, message.responseModel);
    const change = served && modelSwitchKey(message.model, served);
    if (change && change !== announced) {
      ctx.ui.notify(`Claude switched models: ${served} answered instead of ${message.model}`, "warning");
    }
    announced = change;
  });

  pi.registerCommand("claude-code-status", {
    description: "Check Claude Code login, usage limits and auto-resume",
    handler: async (_args, ctx) => {
      const status = await getClaudeStatus(claudeCodeEnv(), ctx.signal);
      if (!status.available || !status.loggedIn) {
        ctx.ui.notify(status.detail ?? "Claude Code is not ready", "error");
        return;
      }
      const plan = status.plan ? ` (${status.plan})` : "";
      const usage = await readUsage(ctx.signal).catch(() => parseUsage(undefined));
      if (ctx.signal?.aborted) return;
      ctx.ui.notify([
        `Claude Code is installed and logged in${plan}`,
        formatUsage(usage),
        `Auto-resume: ${autoResume() ? "on" : "off"} · /claude-code-auto-resume`,
      ].join("\n"), "info");
    },
  });
}

export { createClaudeCodeProvider } from "./provider.ts";
export { streamClaudeCode } from "./stream.ts";
