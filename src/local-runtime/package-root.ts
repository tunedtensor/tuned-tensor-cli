import { readFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

/** Resolve the unified CLI package root from source tests or bundled dist files. */
export function localRuntimePackageRoot(moduleUrl: string): string {
  const moduleDirectory = dirname(fileURLToPath(moduleUrl));
  const candidates = [
    dirname(moduleDirectory),
    dirname(dirname(moduleDirectory)),
  ];
  const root = candidates.find((candidate) =>
    existsSync(resolve(candidate, "package.json"))
    && existsSync(resolve(candidate, "training/adapter")),
  );
  if (!root) {
    throw new Error("Unable to locate the bundled Tuned Tensor local runtime assets.");
  }
  return root;
}

export async function packageVersion(): Promise<string> {
  try {
    const parsed = JSON.parse(await readFile(resolve(localRuntimePackageRoot(import.meta.url), "package.json"), "utf8")) as { version?: unknown };
    return typeof parsed.version === "string" ? parsed.version : "unknown";
  } catch {
    return "unknown";
  }
}
