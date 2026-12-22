import type { SectionData } from "../sections";

const section = (title: string, items?: string[]): string => {
  if (!items || items.length === 0) return "";
  const body = items.map((i) => `- ${i}`).join("\n");
  return `[${title}]\n${body}`;
};

const BRIEF_MAX_LINES = 120;
const TUI_SAFE_LINE_CHARS = 120;

const wrapLine = (line: string, maxChars: number): string[] => {
  if (line.length <= maxChars) return [line];

  const indent = line.match(/^\s*(?:[-*]\s+|\d+\.\s+)?/)?.[0] ?? "";
  const continuationIndent = indent ? " ".repeat(Math.min(indent.length, 8)) : "";
  const wrapped: string[] = [];
  let remaining = line;
  let prefix = "";

  while (prefix.length + remaining.length > maxChars) {
    const available = Math.max(20, maxChars - prefix.length);
    // available - 1: only a mid-token split fills the line, so unwrapLines can tell the two apart.
    let splitAt = remaining.lastIndexOf(" ", available - 1);
    if (splitAt < Math.floor(available * 0.5)) splitAt = available;

    wrapped.push(prefix + remaining.slice(0, splitAt).trimEnd());
    remaining = remaining.slice(splitAt).trimStart();
    prefix = continuationIndent;
  }

  if (remaining) wrapped.push(prefix + remaining);
  return wrapped;
};

export const wrapLongLines = (text: string, maxChars = TUI_SAFE_LINE_CHARS): string =>
  text.split("\n").flatMap((line) => wrapLine(line, maxChars)).join("\n");

/** Undo wrapLongLines for bullet lists, so a merge sees whole items. */
export const unwrapLines = (text: string): string => {
  const out: string[] = [];
  let prevRaw = "";
  for (const line of text.split("\n")) {
    if (/^ {2}\S/.test(line) && out.length > 0) {
      out[out.length - 1] += (prevRaw.length === TUI_SAFE_LINE_CHARS ? "" : " ") + line.trimStart();
    } else {
      out.push(line);
    }
    prevRaw = line;
  }
  return out.join("\n");
};

/** Range of message refs in the omitted lines, including ranges from earlier omissions. */
const omittedRefs = (lines: string[]): string => {
  let min = Infinity;
  let max = -Infinity;
  for (const line of lines) {
    const refs = line.match(/\((#\d+(?:, #\d+)*)\)(?: x\d+)?$/)?.[1]
      ?? line.match(/^\.\.\.\(\d+ earlier lines omitted, messages (#\d+-#\d+)/)?.[1];
    for (const ref of refs?.match(/\d+/g) ?? []) {
      min = Math.min(min, Number(ref));
      max = Math.max(max, Number(ref));
    }
  }
  return max < 0 ? "" : `, messages #${min}-#${max}: search them with vcc_recall`;
};

export const capBrief = (text: string): string => {
  const lines = text.split("\n");
  if (lines.length <= BRIEF_MAX_LINES) return text;
  const kept = lines.slice(-BRIEF_MAX_LINES);
  // Find first section header to avoid cutting mid-section
  const firstHeader = kept.findIndex((l) => /^\[.+\]/.test(l));
  const clean = firstHeader > 0 ? kept.slice(firstHeader) : kept;
  const dropped = lines.slice(0, lines.length - clean.length);
  const crumbLine = `...(${dropped.length} earlier lines omitted${omittedRefs(dropped)})`;
  return `${crumbLine}\n\n${clean.join("\n")}`;
};

/** Format the summary with cache-friendly section ordering.
 *
 * Stable (merged/accumulated) sections come first so the prompt prefix
 * stays cacheable across compactions. Volatile (always-fresh) sections
 * come last. */
export const formatSummary = (
  data: SectionData,
): string => {
  // Cache-friendly ordering: stable first, volatile last
  const stableSections = [
    section("Session Goal", data.sessionGoal),
    section("User Preferences", data.userPreferences),
    section("Files And Changes", data.filesAndChanges),
    section("Commits", data.commits),
  ].filter(Boolean);

  const volatileSections = [
    section("Type Catalog", data.typeCatalog),
    section("Outstanding Context", data.outstandingContext),
    section("Earlier Turns", data.turnSummaries),
  ].filter(Boolean);

  // All header sections (stable + volatile) form the header block
  const allHeaders = [...stableSections, ...volatileSections];

  const parts: string[] = [];
  if (allHeaders.length > 0) {
    parts.push(allHeaders.join("\n\n"));
  }
  if (data.briefTranscript) {
    parts.push(capBrief(data.briefTranscript));
  }

  if (parts.length === 0) return "";

  let result = wrapLongLines(parts.join("\n\n---\n\n"));

  return result;
};
