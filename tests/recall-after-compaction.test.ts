import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "fs";
import { tmpdir } from "os";
import { join } from "path";
import { registerVccRecallCommand } from "../src/commands/vcc-recall";
import { unwrapLines, wrapLongLines } from "../src/core/format";
import { renderMessage } from "../src/core/render-entries";
import { searchEntries } from "../src/core/search-entries";
import { compile } from "../src/core/summarize";
import { extractGoals } from "../src/extract/goals";
import { PI_VCC_COMPACT_INSTRUCTION, registerBeforeCompactHook } from "../src/hooks/before-compact";
import { registerRecallTool } from "../src/tools/recall";

let dir: string;
let oldConfig: string | undefined;
beforeAll(() => {
  dir = mkdtempSync(join(tmpdir(), "pi-vcc-recall-after-"));
  oldConfig = process.env.PI_VCC_CONFIG_PATH;
  process.env.PI_VCC_CONFIG_PATH = join(dir, "config.json");
});
afterAll(() => {
  if (oldConfig === undefined) delete process.env.PI_VCC_CONFIG_PATH;
  else process.env.PI_VCC_CONFIG_PATH = oldConfig;
  rmSync(dir, { recursive: true, force: true });
});

const user = (id: string, content: string) => ({ id, type: "message", message: { role: "user", content } });
const assistant = (id: string, text: string) => ({
  id, type: "message", message: { role: "assistant", content: [{ type: "text", text }], stopReason: "stop" },
});
const search = (messages: any[], query: string) =>
  searchEntries(messages.map((m, i) => renderMessage(m, i)), messages, query).map((h) => h.index);

describe("recall after repeated compactions", () => {
  // Compacts twice through the real hook, with an abandoned branch between the two.
  const setup = () => {
    let hook: any;
    registerBeforeCompactHook({ on: (n: string, h: any) => { if (n === "session_before_compact") hook = h; } } as any);
    const file: any[] = [];
    const branch: any[] = [];
    const add = (...es: any[]) => { file.push(...es); branch.push(...es); };
    const compact = (id: string, previousSummary?: string) => {
      const { compaction } = hook({
        customInstructions: PI_VCC_COMPACT_INSTRUCTION,
        branchEntries: branch,
        preparation: { previousSummary, fileOps: { read: [], written: [], edited: [] }, tokensBefore: 1000 },
      }, { sessionManager: { getEntries: () => file }, ui: { notify() {} } });
      add({ id, type: "compaction", ...compaction });
      return compaction;
    };
    add(user("a1", "first alpha request"), assistant("a2", "alpha answer"), user("a3", "second beta request"), assistant("a4", "beta answer"));
    const first = compact("c1");
    file.push(user("x1", "abandoned branch message"));
    add(user("b1", "third gamma request"), assistant("b2", "gamma answer"), user("b3", "fourth delta request"), assistant("b4", "delta answer"));
    const second = compact("c2", first.summary);
    const sessionFile = join(dir, "session.jsonl");
    writeFileSync(sessionFile, file.map((e) => JSON.stringify(e)).join("\n"));
    const ctx = { sessionManager: { getSessionFile: () => sessionFile, getBranch: () => branch, getEntries: () => file }, ui: { notify() {} } };
    let tool: any;
    registerRecallTool({ registerTool: (t: any) => { tool = t; } } as any);
    const recall = async (params: any): Promise<string> =>
      (await tool.execute("t", params, undefined, undefined, ctx)).content[0].text;
    return { second, recall, ctx };
  };

  test("every (#N) in the summary expands to the message it stands for", async () => {
    const { second, recall } = setup();
    const refs = [...second.summary.split("\n---\n")[1].matchAll(/^(.+) \(#(\d+)\)$/gm)];
    expect(refs.map((m) => Number(m[2]))).toEqual([0, 1, 2, 3, 5, 6]);
    for (const [, text, index] of refs) expect(await recall({ expand: [Number(index)] })).toContain(text);
  });

  test("compaction:N is 1-based and covers only that segment", async () => {
    const { recall } = setup();
    expect(await recall({ query: "alpha", scope: "compaction:1" })).toContain("first alpha request");
    expect(await recall({ query: "alpha", scope: "compaction:2" })).toContain("No matches");
    expect(await recall({ query: "gamma", scope: "compaction:2" })).toContain("third gamma request");
    expect(await recall({ query: "alpha", scope: "compaction:0" })).toContain("No compaction found");
  });

  test("the slash command honours compaction scope", async () => {
    const { ctx } = setup();
    let command: any;
    const sent: string[] = [];
    registerVccRecallCommand({
      registerCommand: (_: string, c: any) => { command = c; },
      sendMessage: (m: any) => sent.push(m.content),
    } as any);
    await command.handler("alpha scope:compaction:2", ctx);
    await command.handler("alpha scope:compaction:1", ctx);
    expect(sent[0]).toContain("No matches");
    expect(sent[1]).toContain("first alpha request");
  });
});

describe("summary merge", () => {
  test("keeps every file path across repeated merges", () => {
    const paths = Array.from({ length: 30 }, (_, i) => `/home/user/project/src/some/module/file${i}.ts`);
    paths.push(`/home/user/${"deep/".repeat(40)}long.ts`);
    let summary = wrapLongLines(`[Files And Changes]\n- Modified: ${paths.join(", ")}\n\n---\n\n[user]\nhi`);
    for (let i = 0; i < 5; i++) {
      summary = compile({ messages: [{ role: "user", content: "go on" } as any], previousSummary: summary });
    }
    const merged = unwrapLines(summary);
    for (const p of paths) expect(merged).toContain(p);
  });

  test("pins the original goal and bounds breadcrumbs", () => {
    let summary: string | undefined;
    for (let i = 0; i < 80; i++) {
      summary = compile({ messages: [{ role: "user", content: `implement widget number${i} now` } as any], previousSummary: summary });
    }
    const goals = unwrapLines(summary!).match(/\[Session Goal\]\n([\s\S]*?)\n\n/)![1].split("\n");
    expect(goals).toContain("- implement widget number0 now");
    const crumbs = goals.filter((l) => l.startsWith("- ...recall:"));
    expect(crumbs).toHaveLength(1);
    expect(crumbs[0].split(",").length).toBeLessThanOrEqual(40);
  });

  test("the omission line names the range to search", () => {
    const messages = Array.from({ length: 200 }, (_, i) => ({ role: i % 2 ? "assistant" : "user", content: `message ${i}` }) as any);
    expect(compile({ messages })).toMatch(/earlier lines omitted, messages #0-#\d+: search them with vcc_recall/);
  });
});

describe("search", () => {
  const messages = [
    { role: "user", content: "o ghost aparece na demo" },
    { role: "assistant", content: [{ type: "text", text: "a opção correta fica em before-compact.ts" }] },
    { role: "assistant", content: [{ type: "toolCall", id: "r1", name: "codemode", arguments: { code: "await tools.vcc_recall({query:'ghost'})" } }] },
    { role: "toolResult", toolCallId: "r1", toolName: "codemode", content: [{ type: "text", text: "ghost ghost ghost" }] },
  ];

  test("a question with punctuation is searched by words", () => {
    expect(search(messages, "o que é o ghost?")[0]).toBe(0);
    expect(search(messages, "before-compact.ts (opção)")).toEqual([1]);
    expect(search(messages, "???")).toEqual([]);
  });

  test("ignores accents both ways", () => {
    expect(search(messages, "opcao")).toEqual([1]);
    expect(search([{ role: "user", content: "opcao" }], "opção")).toEqual([0]);
  });

  test("ranks earlier recall calls last", () => {
    const hits = search(messages, "ghost");
    expect(hits[0]).toBe(0);
    expect(hits).toHaveLength(3);
  });
});

test("detects a new task in Portuguese", () => {
  const goals = extractGoals([
    { kind: "user", text: "arrumar o login" },
    { kind: "user", text: "agora vamos corrigir a gravação da demo" },
    { kind: "user", text: "pode fazer isso" },
  ]);
  expect(goals).toEqual(["arrumar o login", "[Scope change]", "agora vamos corrigir a gravação da demo"]);
});
