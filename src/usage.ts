import { getClaudeUsage } from "./claude-cli.ts";
import { claudeCodeEnv } from "./provider.ts";

interface UsageWindow {
  label: string;
  used?: number;
  resetMs?: number;
}

function record(value: unknown): Record<string, unknown> | undefined {
  return value && typeof value === "object" ? value as Record<string, unknown> : undefined;
}

// T3 Code's claudeUsageLimits: get_usage reports percentages, unlike the 0–1 stream events.
function window(label: string, raw: unknown): UsageWindow {
  const data = record(raw);
  const percent = data?.utilization;
  const resetMs = typeof data?.resets_at === "string" ? Date.parse(data.resets_at) : NaN;
  return {
    label,
    used: typeof percent === "number" && Number.isFinite(percent) ? Math.max(0, Math.min(100, percent)) : undefined,
    resetMs: Number.isFinite(resetMs) ? resetMs : undefined,
  };
}

function percentOf(used: unknown, limit: unknown) {
  return typeof used === "number" && used >= 0 && typeof limit === "number" && limit > 0
    ? (used / limit) * 100 : undefined;
}

function monthlyPercent(limits: Record<string, unknown> | undefined) {
  const spend = record(limits?.spend);
  const used = record(spend?.used);
  const limit = record(spend?.limit);
  if (spend?.enabled === true && used && limit && used.currency === limit.currency && used.exponent === limit.exponent) {
    const percent = percentOf(used.amount_minor, limit.amount_minor);
    if (percent !== undefined) return percent;
  }
  const extra = record(limits?.extra_usage);
  if (extra?.is_enabled === true) return percentOf(extra.used_credits, extra.monthly_limit) ?? extra.utilization;
  return spend?.enabled === true ? spend.percent : undefined;
}

export function parseUsage(raw: unknown) {
  const limits = record(raw);
  const account = [window("5 hour limit", limits?.five_hour), window("Weekly limit", limits?.seven_day)];
  const scoped: UsageWindow[] = [];
  if (Array.isArray(limits?.model_scoped)) {
    for (const entry of limits.model_scoped) {
      const name = record(entry)?.display_name;
      if (typeof name === "string" && name.trim()) scoped.push(window(name, entry));
    }
  }
  const monthly = monthlyPercent(limits);
  if (typeof monthly === "number") scoped.push(window("Monthly spend", { utilization: monthly }));
  return { account, scoped };
}

export async function readUsage(signal?: AbortSignal) {
  return parseUsage(await getClaudeUsage(claudeCodeEnv(), signal));
}

// A full model-specific bucket need not apply to this request. Don't guess from
// an unrelated reset, or wake up while another account limit is still blocking.
export function accountReset({ account }: ReturnType<typeof parseUsage>): number | undefined {
  const full = account.filter((limit) => limit.used === 100);
  const reset = Math.max(...full.map((limit) => limit.resetMs ?? NaN));
  return Number.isFinite(reset) ? reset : undefined;
}

export function formatReset(ms: number): string {
  const local = new Date(ms).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
  const minutes = Math.ceil((ms - Date.now()) / 60_000);
  if (minutes <= 0) return `${local} (past)`;
  const days = Math.floor(minutes / 1440);
  const hours = Math.floor(minutes / 60) % 24;
  const relative = [days && `${days}d`, hours && `${hours}h`, minutes % 60 && `${minutes % 60}m`].filter(Boolean);
  return `${local} (in ${relative.join(" ")})`;
}

export function formatUsage({ account, scoped }: ReturnType<typeof parseUsage>): string {
  return [...account, ...scoped].map(({ label, used, resetMs }) => {
    if (used === undefined) return `- ${label}: unavailable`;
    const percent = Math.round(used);
    const reset = resetMs === undefined ? "reset time unavailable" : `resets ${formatReset(resetMs)}`;
    return `- ${label}: ${100 - percent}% available (${percent}% used); ${reset}`;
  }).join("\n");
}
