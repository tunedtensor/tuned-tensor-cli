import type { AuthInteraction, AuthPrompt } from "@earendil-works/pi-ai";
import { fuzzyFilter, Input, renderFakeCursor, SelectList, truncateToWidth, type SelectItem } from "@earendil-works/pi-tui";
import chalk from "chalk";
import { withDetachedKeypress } from "./secret-prompt.js";
import { sanitizeTerminalText } from "./terminal-markdown.js";

interface Choice extends SelectItem {
  action?: string;
}

export interface ModelDialog extends AuthInteraction {
  pick(title: string, items: Choice[], options?: {
    query?: string;
    signal?: AbortSignal;
    refresh?: (signal: AbortSignal) => Promise<{ items: Choice[]; failed: boolean }>;
  }): Promise<string>;
}

export type RunModelDialog = (run: (dialog: ModelDialog) => Promise<void>) => Promise<void>;

// Pi normally converts its cursor markers in the full-screen renderer.
const [cursorStart, cursorEnd] = renderFakeCursor("|").split("|");
function renderInput(field: Input, width: number) {
  return field.render(width).map(row => row.replace(cursorStart!, "\x1b[7m").replace(cursorEnd!, "\x1b[27m").trimEnd());
}

const clean = (text: string) => sanitizeTerminalText(text).replace(/\s+/g, " ").trim();

/** Keep Pi prompts out of the shell editor, its history and the queued chat input. */
export function terminalModelDialog(input: NodeJS.ReadableStream, output: NodeJS.WritableStream): RunModelDialog {
  const terminal = output as NodeJS.WriteStream;
  return run => withDetachedKeypress(input, async () => {
    const controller = new AbortController();
    const cancel = () => controller.abort(new Error("Cancelled"));
    let handleKey: ((data: string) => void) | undefined;
    const keypress = (_text: string, key: { sequence?: string }) => {
      if (controller.signal.aborted) return;
      const data = key?.sequence;
      if (data === "\x03" || data === "\x04" || data === "\x1b") cancel();
      else if (data) handleKey?.(data);
    };
    input.on("keypress", keypress);
    input.once("end", cancel);
    input.once("close", cancel);

    // Redraw just this temporary panel. Never render a secret or redirect URL input.
    let lines = 0;
    function clear() {
      if (lines) output.write(`\r${lines > 1 ? `\x1b[${lines - 1}A` : ""}\x1b[J`);
      lines = 0;
    }
    function draw(rows: string[]) {
      clear();
      const width = Math.max(1, (terminal.columns || 80) - 1);
      const visible = rows.slice(0, terminal.rows || 24).map(row => truncateToWidth(row, width));
      output.write(visible.join("\n"));
      lines = visible.length;
    }

    async function ask(signal: AbortSignal, start: (done: (value: string) => void) => (key: string) => void) {
      signal.throwIfAborted();
      let abort: () => void;
      try {
        return await new Promise<string>((resolve, reject) => {
          abort = () => reject(signal.reason);
          signal.addEventListener("abort", abort, { once: true });
          handleKey = start(resolve);
        });
      } finally {
        signal.removeEventListener("abort", abort!);
        handleKey = undefined;
        clear();
      }
    }

    const dialog: ModelDialog = {
      signal: controller.signal,
      async pick(title, items, options = {}) {
        const pending = new AbortController();
        const signal = AbortSignal.any([controller.signal, pending.signal, ...(options.signal ? [options.signal] : [])]);
        try {
          return await ask(signal, done => {
            const search = new Input({ prompt: "› ", placeholder: "Type to filter", placeholderStyle: chalk.dim });
            search.setValue(clean(options.query ?? ""));
            let status = options.refresh ? " · refreshing" : "";
            let list: SelectList;
            function filter(keep?: string) {
              const matches = fuzzyFilter(items, search.getValue(), item => `${item.label} ${item.description ?? ""} ${item.value}`);
              list = new SelectList(matches, Math.max(1, Math.min(8, (terminal.rows || 24) - 5)), {
                selectedPrefix: chalk.bold, selectedText: chalk.bold, description: chalk.dim,
                scrollInfo: chalk.dim, noMatch: () => chalk.dim("  No matches. Edit your search or press Esc."),
              }, { minPrimaryColumnWidth: 20, maxPrimaryColumnWidth: 48 });
              if (keep) list.setSelectedIndex(matches.findIndex(item => item.value === keep));
              list.onSelect = item => done(item.value);
              list.onCancel = cancel;
            }
            function render() {
              const width = Math.max(8, (terminal.columns || 80) - 1);
              const selected = list.getSelectedItem() as Choice | null;
              draw([
                chalk.bold(clean(title)) + chalk.dim(status),
                ...renderInput(search, width),
                ...list.render(width),
                chalk.dim(`  ↑↓ move · Enter ${selected?.action ?? "select"} · Esc cancel`),
              ]);
            }
            filter();
            render();
            if (options.refresh) {
              void options.refresh(signal).then(result => {
                if (signal.aborted) return;
                items = result.items;
                status = result.failed ? " · using cached catalog" : "";
                filter(list.getSelectedItem()?.value);
                render();
              }).catch(() => {
                if (signal.aborted) return;
                status = " · using cached catalog";
                render();
              });
            }
            return data => {
              const before = search.getValue();
              if (data === "\r" || data === "\n") return list.handleInput("\r");
              list.handleInput(data);
              search.handleInput(data);
              if (before !== search.getValue()) filter();
              render();
            };
          });
        } finally {
          pending.abort();
        }
      },
      async prompt(prompt: AuthPrompt) {
        const signal = prompt.signal ? AbortSignal.any([controller.signal, prompt.signal]) : controller.signal;
        if (prompt.type === "select") {
          return dialog.pick(prompt.message, prompt.options.map(item => ({
            value: item.id, label: clean(item.label), description: item.description && clean(item.description),
          })), { signal });
        }
        const hidden = prompt.type !== "text";
        const result = await ask(signal, done => {
          const field = new Input({ prompt: "› ", placeholder: prompt.placeholder && clean(prompt.placeholder) });
          field.onSubmit = done;
          const render = () => draw([
            chalk.bold(clean(prompt.message)),
            ...(hidden ? [chalk.dim("› Input hidden · Enter submit · Esc cancel")] : renderInput(field, terminal.columns || 80)),
          ]);
          render();
          return data => {
            field.handleInput(data);
            if (!hidden) render();
          };
        });
        if (prompt.type === "secret" && !result.trim()) throw new Error("Credential cannot be empty.");
        return result.trim();
      },
      notify(event) {
        if (controller.signal.aborted) return;
        clear();
        const info = event.type === "auth_url" ? [event.instructions, event.url]
          : event.type === "device_code" ? [event.verificationUri, `Device code  ${event.userCode}`]
          : event.type === "info" ? [event.message, ...(event.links ?? []).map(link => link.url)]
          : [event.message];
        output.write(info.filter(Boolean).map(line => sanitizeTerminalText(line!)).join("\n") + "\n");
      },
    };
    try {
      await run(dialog);
    } catch (error) {
      if (!controller.signal.aborted) throw error;
    } finally {
      controller.abort();
      input.off("end", cancel);
      input.off("close", cancel);
      clear();
    }
  });
}
