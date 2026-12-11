# Local agent scenarios

Run `npm run test:workflows` from the repository root for these scenarios and
the existing approval, resume, training and serving workflows. Run
`npm run check` before pushing. The default CLI suite discovers the scenarios
automatically. They use temporary projects and need no API key or GPU.

- `common.test.ts` runs the same eight cases and assertions as the live evaluation.
  The cases cover reading a spec, proposing a precise edit, adapter and foundation
  previews, invalid JSON, a configured download, foundation data and an empty
  project with nothing to serve.
- `local-agent.test.ts` checks small contexts, invalid and mixed batches, proposal
  visibility, retry after cancellation or failure, and storage limits.
- `fixture.ts` provides a scripted model stream. Pi runs the actual tool loop.
  Give the fixture an array of calls as one reply to test a mixed batch.

Add shared prompts and assertions in `src/eval/agent-workflows.ts` and the
matching scripted calls in `common.test.ts`. Check observed files, proposals
and tool events. A scripted answer alone cannot establish model quality.

For a real model, follow [local setup](../../../../docs/agent.md#local-inference)
and confirm `tt agent status` points to your intended provider. Run
`npm run eval:agent -- --scenario spec-review` for a smoke check or
`npm run eval:agent -- --timeout-seconds 240` for all cases. Inspect the answers
flagged for human review. The runner uses the configured provider, which may
be remote and may charge for inference. It never approves proposals.
