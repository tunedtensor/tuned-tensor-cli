import { afterEach, expect, it, vi } from "vitest";
import { withCooking } from "../cooking.js";

afterEach(() => vi.useRealTimers());

function terminal(isTTY = true) {
  const writes: string[] = [];
  const stream = { isTTY, columns: 80, rows: 24, write: (s: string) => writes.push(s) } as unknown as NodeJS.WriteStream;
  return { stream, writes };
}

it("only squeezes the stack during long quiet gaps, clearing before progress and on failure", async () => {
  vi.useFakeTimers();
  for (const key of ["NO_COLOR", "FORCE_COLOR", "TT_PROGRESS_TTY", "TERM"]) vi.stubEnv(key, undefined);
  const { stream, writes } = terminal();
  try {
    await expect(withCooking(true, async write => {
      vi.advanceTimersByTime(9999);
      expect(writes).toEqual([]);
      vi.advanceTimersByTime(700);
      expect(writes[0]).toContain("Cooking");
      expect(writes[0]).toContain("⠰⣶");
      expect(writes.at(-1)).toContain("⣭⣭⣭");
      write("\rbar");
      const count = writes.length;
      vi.advanceTimersByTime(20000);
      expect(writes).toHaveLength(count);
      write("done\n");
      vi.advanceTimersByTime(10000);
      expect(writes.at(-1)).toContain("Cooking");
      throw new Error("failed");
    }, stream)).rejects.toThrow("failed");
    expect(writes.at(-1)).toBe("\r\x1b[3A\x1b[J");
    expect(vi.getTimerCount()).toBe(0);
  } finally {
    vi.unstubAllEnvs();
  }
});

it.each([[false, true], [true, false]])("leaves quiet runs and redirected logs alone", async (enabled, tty) => {
  vi.useFakeTimers();
  const { stream, writes } = terminal(tty);
  await withCooking(enabled, async write => {
    write("progress\n");
    vi.advanceTimersByTime(30000);
  }, stream);
  expect(writes).toEqual(["progress\n"]);
});
