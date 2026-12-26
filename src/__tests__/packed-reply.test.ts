import { it, expect } from "vitest";
import { COMMAND_GROUPS, parseCommandArguments } from "../local-runtime/cli-definitions.js";
import { packedReply } from "../local-runtime/packed-reply.js";

it("accepts a local directory, a prompt and a token limit", () => {
  const definition = COMMAND_GROUPS.models!.subcommands.reply!;
  expect(parseCommandArguments(["./student", "--prompt", "Two plus two?", "--max-tokens", "32"], definition))
    .toEqual(["./student"]);
  expect(() => parseCommandArguments(["./student", "--prompt", "hi", "--backend", "remote"], definition)).toThrow();
});

it("rejects invalid prompt requests before loading the runtime", async () => {
  await expect(packedReply("missing", "   ")).rejects.toThrow(/--prompt/);
  for (const n of [0, -1, 1.5, NaN, 4097]) {
    await expect(packedReply("missing", "hi", n)).rejects.toThrow(/--max-tokens/);
  }
});
