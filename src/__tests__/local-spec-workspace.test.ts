import { symlinkSync } from "./platform-fixtures.js";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { createHash } from "node:crypto";
import { existsSync, lstatSync, mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { rename, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Value } from "typebox/value";
import {
  assertSpecWriteSupported,
  createLocalSpecProject,
  fingerprintWorkspace,
  fingerprintWorkspaceInfo,
  LocalProjectSpecSchema,
  prepareLocalSpecProject,
} from "../local-spec-workspace.js";

let workspace: string;

const spec = {
  name: "Sentiment classifier",
  base_model: "Qwen/Qwen3.5-2B" as const,
  system_prompt: "Classify sentiment and return only the label.",
  guidelines: ["Return positive, neutral, or negative."],
  constraints: ["Return one lowercase label."],
  examples: [
    { input: "Excellent work.", output: "positive" },
    { input: "This is disappointing.", output: "negative" },
  ],
};

beforeEach(() => {
  workspace = mkdtempSync(join(tmpdir(), "tt-local-spec-workspace-"));
});

afterEach(() => {
  rmSync(workspace, { recursive: true, force: true });
});

describe("local spec workspace", () => {
  const specPath = () => join(workspace, "tunedtensor.json");

  it("gives sibling directories created back to back distinct fingerprints", async () => {
    // Windows file IDs exceed 2^53 and its file times are coarse, so a lossy
    // inode once made neighbouring workspaces look identical.
    const directories = Array.from({ length: 8 }, (_, index) => {
      const directory = join(workspace, `sibling-${index}`);
      mkdirSync(directory);
      return directory;
    });
    const fingerprints = await Promise.all(directories.map(fingerprintWorkspace));
    expect(new Set(fingerprints).size).toBe(directories.length);
    expect(await fingerprintWorkspace(directories[0]!)).toBe(fingerprints[0]);
  });

  it("keeps file IDs above 2^53 distinct", () => {
    const stats = { dev: 7n, birthtimeNs: 1_795_044_330_425_801_800n };
    const ino = 2n ** 60n + 1n;
    // These IDs round to the same JavaScript number.
    expect(Number(ino)).toBe(Number(ino + 1n));
    expect(fingerprintWorkspaceInfo({ ...stats, ino }))
      .not.toBe(fingerprintWorkspaceInfo({ ...stats, ino: ino + 1n }));
  });

  it("keeps the fingerprint format of earlier releases where it was already exact", async () => {
    const legacy = lstatSync(workspace);
    const exact = lstatSync(workspace, { bigint: true });
    const hash = (identity: string) => createHash("sha256").update(identity).digest("hex");
    // Number stats were exact for small IDs (Linux, macOS); Windows NTFS IDs
    // often exceed 2^53, where only the BigInt digits identify the folder.
    const legacyWasExact = Number.isSafeInteger(legacy.ino) && Number.isSafeInteger(legacy.dev);
    const expected = legacyWasExact
      ? hash(`${legacy.dev}:${legacy.ino}:${legacy.birthtimeMs}`)
      : hash(`${exact.dev}:${exact.ino}:${legacy.birthtimeMs}`);
    expect(await fingerprintWorkspace(workspace)).toBe(expected);
  });

  it("validates foundation execution settings before proposing a new spec", async () => {
    const { base_model: _model, ...behavior } = spec;
    await expect(prepareLocalSpecProject(workspace, {
      ...behavior, engine: "foundation", foundation: { nproc_per_node: 2 },
    })).rejects.toThrow(/nproc_per_node must be 1/);
    expect(existsSync(specPath())).toBe(false);
  });

  it("accepts the certified Nemotron Lightning model in local specs", async () => {
    const spec = {
      name: "Nemotron Worker",
      base_model: "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
      system_prompt: "Return one label.",
      guidelines: ["Return the requested label."],
      examples: [
        { input: "good", output: "positive" },
        { input: "bad", output: "negative" },
      ],
    };

    expect(Value.Check(LocalProjectSpecSchema, spec)).toBe(true);
  });
  it("accepts the certified Muse Glimmer model in local specs", async () => {
    const spec = {
      name: "Muse Glimmer Worker",
      base_model: "meta-models/Muse-Glimmer-30B",
      system_prompt: "Return one label.",
      guidelines: ["Return the requested label."],
      examples: [
        { input: "good", output: "positive" },
        { input: "bad", output: "negative" },
      ],
    };

    expect(Value.Check(LocalProjectSpecSchema, spec)).toBe(true);
  });
  it("explains unsupported secure writes before approval", () => {
    expect(() => assertSpecWriteSupported("darwin")).toThrow(/tt init/);
    expect(() => assertSpecWriteSupported("linux")).not.toThrow();
    expect(() => assertSpecWriteSupported("win32")).not.toThrow();
  });

  it("applies the shared behavior-spec rules to new specs", async () => {
    await expect(prepareLocalSpecProject(workspace, {
      ...spec,
      examples: [{ input: "Classify this.", output: "positive" }],
    })).rejects.toThrow(/at least two examples/i);
    await expect(prepareLocalSpecProject(workspace, {
      ...spec,
      examples: [
        { input: "Classify this.", output: "positive" },
        { input: "Classify this.", output: "negative" },
      ],
    })).rejects.toThrow(/repeats an input/i);
    expect(existsSync(specPath())).toBe(false);
  });

  it("targets tunedtensor.json in the workspace itself", async () => {
    await expect(prepareLocalSpecProject(workspace, spec)).resolves.toMatchObject({
      specPath: "./tunedtensor.json",
    });
  });

  it("refuses an existing spec and symlinked workspace roots", async () => {
    writeFileSync(specPath(), "{}");
    await expect(prepareLocalSpecProject(workspace, spec)).rejects.toThrow(
      /refusing to overwrite existing \.\/tunedtensor\.json/i,
    );

    const parent = mkdtempSync(join(tmpdir(), "tt-local-spec-link-"));
    const link = join(parent, "workspace-link");
    symlinkSync(workspace, link, "dir");
    try {
      await expect(prepareLocalSpecProject(link, spec)).rejects.toThrow(
        /real directory, not a symlink/i,
      );
    } finally {
      rmSync(parent, { recursive: true, force: true });
    }
  });

  it("revalidates tamperable action arguments and workspace identity", async () => {
    const prepared = await prepareLocalSpecProject(workspace, spec);
    await expect(createLocalSpecProject(
      workspace,
      { ...spec, base_model: "not a repo id" },
      prepared.workspaceFingerprint,
    )).rejects.toThrow(/canonical tunedtensor\.json schema/i);
    await expect(createLocalSpecProject(workspace, spec, "0".repeat(64))).rejects.toThrow(/workspace changed/i);
    expect(existsSync(specPath())).toBe(false);
  });

  it("creates private canonical JSON and never overwrites it", async () => {
    const prepared = await prepareLocalSpecProject(workspace, spec);
    await expect(createLocalSpecProject(workspace, spec, prepared.workspaceFingerprint)).resolves.toEqual({
      created: true,
      path: "./tunedtensor.json",
    });

    expect(JSON.parse(readFileSync(specPath(), "utf8"))).toEqual({ id: expect.stringMatching(/^[0-9a-f-]{36}$/), ...spec });
    if (process.platform !== "win32") expect(lstatSync(specPath()).mode & 0o777).toBe(0o600);
    await expect(createLocalSpecProject(workspace, spec, prepared.workspaceFingerprint)).rejects.toThrow(
      /refusing to overwrite/i,
    );
  });

  it("preserves a colliding spec created after approval", async () => {
    const prepared = await prepareLocalSpecProject(workspace, spec);

    await expect(createLocalSpecProject(workspace, spec, prepared.workspaceFingerprint, {
      writeFile: async (path, data, options) => {
        await writeFile(path, "external content", options);
        await writeFile(path, data, options);
      },
    })).rejects.toMatchObject({ outcome: "not_applied" });

    expect(readFileSync(specPath(), "utf8")).toBe("external content");
  });

  it.runIf(process.platform !== "win32").each(["symlink", "directory", "missing"])("reports an unknown outcome when the workspace becomes %s during writing", async (replacement) => {
    const prepared = await prepareLocalSpecProject(workspace, spec);
    const movedWorkspace = `${workspace}-moved`;
    const outside = mkdtempSync(join(tmpdir(), "tt-local-spec-root-outside-"));

    try {
      await expect(createLocalSpecProject(workspace, spec, prepared.workspaceFingerprint, {
        writeFile: async (path, data, options) => {
          await rename(workspace, movedWorkspace);
          if (replacement === "symlink") symlinkSync(outside, workspace, "dir");
          if (replacement === "directory") mkdirSync(workspace);
          await writeFile(path, data, options);
        },
      })).rejects.toMatchObject({ outcome: "unknown" });

      expect(existsSync(join(outside, "tunedtensor.json"))).toBe(false);
      expect(existsSync(join(movedWorkspace, "tunedtensor.json"))).toBe(true);
    } finally {
      rmSync(workspace, { recursive: true, force: true });
      rmSync(movedWorkspace, { recursive: true, force: true });
      rmSync(outside, { recursive: true, force: true });
    }
  });

  it("keeps an ambiguous written spec and reports an unknown outcome", async () => {
    const prepared = await prepareLocalSpecProject(workspace, spec);

    await expect(createLocalSpecProject(workspace, spec, prepared.workspaceFingerprint, {
      writeFile: async (path, data, options) => {
        await writeFile(path, data, options);
        throw new Error("injected post-write failure");
      },
    })).rejects.toMatchObject({ outcome: "unknown" });

    expect(JSON.parse(readFileSync(specPath(), "utf8"))).toEqual({ id: expect.any(String), ...spec });
  });

  it.runIf(process.platform === "win32")("prevents workspace replacement during an approved Windows create", async () => {
    const prepared = await prepareLocalSpecProject(workspace, spec);
    await createLocalSpecProject(workspace, spec, prepared.workspaceFingerprint, {
      writeFile: async (path, data, options) => {
        await expect(rename(workspace, workspace + "-moved")).rejects.toThrow();
        await writeFile(path, data, options);
      },
    });
    expect(JSON.parse(readFileSync(specPath(), "utf8"))).toMatchObject(spec);
  });
});
