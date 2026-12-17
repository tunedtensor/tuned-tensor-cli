import chalk from "chalk";
import { STACK } from "./tensor-mark.js";
import { formatDuration } from "./local-runtime/progress-bar.js";

// Bring the four planes together, spreading the edges slightly under pressure.
// All frames occupy the same four rows, including the fully compressed pose.
const poses = [
  STACK,
  ["   ⣀⣀⣀", "  ⢾⣝⢦⣀⣈⣳⡄", " ⠰⣞⣭⣍⣓⣺⡅", "   ⠉⠒⠒⠋"],
  ["", "  ⢴⣫⠛⠛⠛⢶⣄", " ⠰⣭⣝⣛⣛⣻⡅", "    ⠉⠉"],
  ["", " ⢀⣤⣒⣒⣒⣒⣦⣄", " ⠈⠿⣯⣭⣭⣭⠟⠁", ""],
] as const;
const cycle = [0, 0, 1, 2, 3, 3, 2, 1, 0, 0, 0, 0];
const erase = "\r\x1b[3A\x1b[J";

/** The live indicator yields to actual progress, including in-place download bars. */
export async function withCooking<T>(
  enabled: boolean,
  run: (write: (text: string) => void) => Promise<T>,
  stream: NodeJS.WriteStream = process.stderr,
): Promise<T> {
  const write = (text: string) => { stream.write(text); };
  if (!enabled || !stream.isTTY || process.env.TERM === "dumb" || process.env.TT_PROGRESS_TTY === "0"
      || process.env.NO_COLOR !== undefined || process.env.FORCE_COLOR === "0") return run(write);

  const started = Date.now();
  let frame = 0;
  let timeout: NodeJS.Timeout | undefined;
  function reset() {
    clearTimeout(timeout);
    if (frame) write(erase);
    frame = 0;
  }
  function draw() {
    if (stream.columns < 34 || stream.rows < 6) return reset();
    const mark = poses[cycle[frame % cycle.length]!]!;
    const time = formatDuration((Date.now() - started) / 1000);
    const label = chalk.bold("Cooking…") + chalk.dim(`  ${time}`);
    write((frame ? erase : "") + [mark[0], mark[1].padEnd(12) + label, mark[2], mark[3]].join("\n"));
    frame++;
    timeout = setTimeout(draw, 155).unref();
  }
  const schedule = () => { timeout = setTimeout(draw, 10_000).unref(); };
  schedule();
  try {
    return await run(text => {
      reset();
      write(text);
      if (text.endsWith("\n")) schedule();
    });
  } finally {
    reset();
  }
}
