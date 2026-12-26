import { readFileSync } from "node:fs";
import { Ajv2020 } from "ajv/dist/2020.js";
import { describe, expect, it } from "vitest";
import schema from "../../docs/pipeline-v1.schema.json";
import { parsePipeline, pipelineHash } from "../pipeline-contract.js";
import hashes from "./fixtures/pipeline/hashes.json";

function fixture(name: string): unknown {
  const url = new URL(`./fixtures/pipeline/${name}.json`, import.meta.url);
  return JSON.parse(readFileSync(url, "utf8"));
}

describe("Pipeline v1 schema and golden fixtures", () => {
  const validate = new Ajv2020({ allErrors: true, strict: false }).compile(schema);

  it.each(Object.entries(hashes))("preserves the %s document and hash", (name, hash) => {
    const input = fixture(`${name}.input`);
    expect(validate(input), JSON.stringify(validate.errors)).toBe(true);
    expect(parsePipeline(input)).toEqual(fixture(`${name}.normalized`));
    expect(pipelineHash(input)).toBe(hash);
  });

  it("rejects forward references even when the document matches the schema", () => {
    const input = fixture("invalid-forward-reference.input");
    expect(validate(input)).toBe(true);
    expect(() => parsePipeline(input)).toThrow(/prior step/i);
  });
});
