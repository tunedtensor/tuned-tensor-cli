import { constants as osConstants } from "node:os";
import { spawn } from "node:child_process";
import type { EventEmitter } from "node:events";
import { windowsChildSignals } from "./local-runtime/windows-child-signals.js";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { resolve } from "node:path";
import {
  adaptLocalCliText,
  renderLocalOutput,
  type LocalOutputPayload,
} from "./local-output.js";

export interface LocalCommandOptions {
  jsonMode?: boolean;
  cwd?: string;
  env?: NodeJS.ProcessEnv;
  entrypoint?: string;
  nodeExecutable?: string;
  stdin?: NodeJS.ReadableStream;
  stdout?: NodeJS.WritableStream;
  stderr?: NodeJS.WritableStream;
  signals?: Pick<EventEmitter, "on" | "off">;
}

export interface LocalCommandResult extends LocalOutputPayload {
  entrypoint: string | null;
}

export function resolveLocalCliEntrypoint(): string {
  const entrypoint = fileURLToPath(new URL("./local-runtime.js", import.meta.url));
  if (!existsSync(entrypoint)) {
    throw new Error(
      "The bundled local runtime is missing. Rebuild or reinstall @tuned-tensor/cli.",
    );
  }
  return entrypoint;
}

export function localCommandStreamsStdout(args: readonly string[]): boolean {
  const serves = args[0] === "serve"
    || (args[0] === "models" && args[1] === "serve");
  return serves
    && !args.includes("--print-command")
    && !args.includes("--help")
    && !args.includes("-h");
}

function parseJsonOutput(stdout: string): {
  hasJson: boolean;
  json: unknown;
} {
  if (!stdout.trim()) return { hasJson: false, json: undefined };
  try {
    return { hasJson: true, json: JSON.parse(stdout) as unknown };
  } catch {
    return { hasJson: false, json: undefined };
  }
}

function signalExitCode(signal: NodeJS.Signals | null): number {
  if (!signal) return 1;
  const signalNumber = osConstants.signals[signal];
  return typeof signalNumber === "number" ? 128 + signalNumber : 1;
}

function writeStream(stream: NodeJS.WritableStream, chunk: string): void {
  stream.write(chunk);
}

async function spawnLocalCli(args: {
  entrypoint: string;
  commandArgs: string[];
  cwd: string;
  env: NodeJS.ProcessEnv;
  nodeExecutable: string;
  streamingStdout: boolean;
  jsonMode: boolean;
  stdin?: NodeJS.ReadableStream;
  stdout?: NodeJS.WritableStream;
  stderr?: NodeJS.WritableStream;
  signals?: Pick<EventEmitter, "on" | "off">;
}): Promise<{
  exitCode: number;
  signal: NodeJS.Signals | null;
  stdout: string;
  stderr: string;
  errorMessage?: string;
}> {
  const output = args.stdout ?? process.stdout;
  const errors = args.stderr ?? process.stderr;
  // The child's stderr is a pipe; tell it whether our stderr is a terminal so
  // download progress redraws in place instead of printing a line per update.
  const errorTerminal = errors as NodeJS.WriteStream;
  const childEnv: NodeJS.ProcessEnv = errorTerminal.isTTY && !args.jsonMode && args.env.TT_PROGRESS_TTY === undefined
    ? { ...args.env, TT_PROGRESS_TTY: "1", TT_PROGRESS_COLUMNS: String(errorTerminal.columns ?? 100) }
    : args.env;
  const pipeInput = Boolean(args.stdin && args.stdin !== process.stdin);
  const pipeStreamingOutput = args.streamingStdout
    && Boolean(args.stdout && args.stdout !== process.stdout);
  const child = spawn(
    args.nodeExecutable,
    [args.entrypoint, ...args.commandArgs],
    {
      cwd: args.cwd,
      env: process.platform === "win32" ? { ...childEnv, TT_PARENT_IPC: "1" } : childEnv,
      stdio: [
        pipeInput ? "pipe" : "inherit",
        args.streamingStdout && !pipeStreamingOutput ? "inherit" : "pipe",
        "pipe",
        ...(process.platform === "win32" ? ["ipc" as const] : []),
      ],
      detached: process.platform !== "win32",
      windowsHide: true,
    },
  );

  if (pipeInput && args.stdin && child.stdin) args.stdin.pipe(child.stdin);
  let stdout = "";
  let stderr = "";
  child.stdout?.setEncoding("utf8");
  child.stderr?.setEncoding("utf8");
  child.stdout?.on("data", (chunk: string) => {
    if (args.streamingStdout) writeStream(output, chunk);
    else stdout += chunk;
  });
  child.stderr?.on("data", (chunk: string) => {
    stderr += chunk;
    writeStream(
      errors,
      args.jsonMode ? chunk : adaptLocalCliText(chunk),
    );
  });

  return new Promise((resolveChild) => {
    let spawnError: Error | undefined;
    const windowsSignals = windowsChildSignals(child);
    const forwardSignal = (signal: NodeJS.Signals) => {
      // SIGHUP has no cleanup handler in the standalone local CLI. Translate
      // it to SIGTERM so its Python/server subtree is stopped deliberately.
      const childSignal = signal === "SIGHUP" ? "SIGTERM" : signal;
      if (windowsSignals.forward(childSignal)) return;
      if (child.pid && process.platform !== "win32") {
        try {
          process.kill(-child.pid, childSignal);
          return;
        } catch {
          // The child may have exited between signal delivery and forwarding.
        }
      }
      child.kill(childSignal);
    };
    const onSigint = () => forwardSignal("SIGINT");
    const onSigterm = () => forwardSignal("SIGTERM");
    const onSighup = () => forwardSignal("SIGHUP");
    const signals = args.signals ?? process;
    const cleanup = () => {
      windowsSignals.dispose();
      signals.off("SIGINT", onSigint);
      signals.off("SIGTERM", onSigterm);
      if (process.platform !== "win32") signals.off("SIGHUP", onSighup);
    };
    signals.on("SIGINT", onSigint);
    signals.on("SIGTERM", onSigterm);
    if (process.platform !== "win32") signals.on("SIGHUP", onSighup);
    child.once("error", (error) => {
      spawnError = error;
    });
    child.once("close", (code, signal) => {
      cleanup();
      resolveChild({
        exitCode: spawnError ? 1 : code ?? signalExitCode(signal),
        signal,
        stdout,
        stderr,
        ...(spawnError ? { errorMessage: spawnError.message } : {}),
      });
    });
  });
}

function setupFailure(
  originalArgs: string[],
  error: unknown,
): LocalCommandResult {
  const message = error instanceof Error ? error.message : String(error);
  return {
    args: [...originalArgs],
    entrypoint: null,
    exitCode: 1,
    signal: null,
    stdout: "",
    stderr: "",
    hasJson: false,
    json: undefined,
    streamingStdout: false,
    errorMessage: message,
  };
}

export async function runLocalCommand(
  args: string[],
  options: LocalCommandOptions = {},
): Promise<LocalCommandResult> {
  const cwd = resolve(options.cwd ?? process.cwd());
  try {
    const entrypoint = options.entrypoint ?? resolveLocalCliEntrypoint();
    const streamingStdout = localCommandStreamsStdout(args);
    const result = await spawnLocalCli({
      entrypoint,
      commandArgs: args,
      cwd,
      env: options.env ?? process.env,
      nodeExecutable: options.nodeExecutable ?? process.execPath,
      streamingStdout,
      jsonMode: options.jsonMode ?? false,
      stdin: options.stdin,
      stdout: options.stdout,
      stderr: options.stderr,
      signals: options.signals,
    });
    const parsed = parseJsonOutput(result.stdout);
    return {
      args: [...args],
      entrypoint,
      ...result,
      ...parsed,
      streamingStdout,
    };
  } catch (error) {
    return setupFailure(args, error);
  }
}

async function runValidation(args: string[], options: LocalCommandOptions): Promise<LocalCommandResult> {
  const { parseCommandArguments, readOption, COMMAND_DEFINITIONS } = await import("./local-runtime/cli-definitions.js");
  const { validateProject } = await import("./local-runtime/validate-project.js");
  const cwd = resolve(options.cwd ?? process.cwd());
  let stderr = "";
  const warn = (message: string) => {
    stderr += message + "\n";
    (options.stderr ?? process.stderr).write((options.jsonMode ? message : adaptLocalCliText(message)) + "\n");
  };
  const common = { args, entrypoint: null, signal: null, streamingStdout: false };
  try {
    const [path = "tunedtensor.json"] = parseCommandArguments(args.slice(1), COMMAND_DEFINITIONS.validate!);
    const config = readOption(args, "--config");
    const json = await validateProject(resolve(cwd, path), config ? resolve(cwd, config) : undefined, cwd, warn);
    return { ...common, exitCode: 0, stdout: JSON.stringify(json, null, 2) + "\n", stderr, hasJson: true, json };
  } catch (error) {
    warn(error instanceof Error ? error.message : String(error));
    return { ...common, exitCode: 1, stdout: "", stderr, hasJson: false, json: undefined };
  }
}

export async function executeLocalCommand(
  args: string[],
  options: LocalCommandOptions = {},
): Promise<LocalCommandResult> {
  // Use the child for help, injected executables and isolated environments.
  const direct = args[0] === "validate" && !args.includes("--help") && !args.includes("-h")
    && !options.entrypoint && !options.nodeExecutable && !options.signals
    && (!options.env || options.env.TT_LOCAL_HOME === process.env.TT_LOCAL_HOME);
  const result = direct ? await runValidation(args, options) : await runLocalCommand(args, options);
  renderLocalOutput(result, {
    jsonMode: options.jsonMode,
    stdout: options.stdout,
  });
  if (result.exitCode !== 0) process.exitCode = result.exitCode;
  return result;
}
