import chalk from "chalk";

// The four-plane TT outline sampled on a 16 × 16 dot grid. Use the
// terminal foreground so the mark works on light and dark backgrounds.
export const MASCOT_NAME = "TT";
export const MASCOT_WIDTH = 11;

const STACK = [
  "  ⠰⣶⠒⠒⢦⡀",
  "  ⢾⣍⡳⣤⣤⣽⠦",
  " ⠰⣞⣧⣍⣓⣺⡅",
  "  ⠈⠙⠦⠖⠛⠁",
];

const PLAIN_STACK = [
  "   _____",
  "  /____/|",
  "  |____|/",
  "  /____/",
];

export function renderMascot(): string[] {
  const rows = chalk.level === 0 ? PLAIN_STACK : STACK;
  return rows.map((row) => row.padEnd(MASCOT_WIDTH));
}

/** One plane for inline status messages. */
export function mascotMark(): string {
  return chalk.level === 0 ? "=" : "▱";
}

export function mascotSays(message: string): string {
  return `${mascotMark()} ${chalk.bold(MASCOT_NAME)} ${chalk.dim("›")} ${message}`;
}

const FAREWELLS = [
  "See you next epoch.",
  "Bye! Your checkpoints are safe with me.",
  "Run tt to pick up where you left off.",
];

export function mascotFarewell(seed = Date.now()): string {
  return mascotSays(FAREWELLS[Math.abs(seed) % FAREWELLS.length]!);
}
