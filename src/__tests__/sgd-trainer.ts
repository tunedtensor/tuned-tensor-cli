import { createHash } from "node:crypto";
import { join } from "node:path";
import { sha256File } from "../local-runtime/audit.js";
import { localRuntimePackageRoot } from "../local-runtime/package-root.js";
import { buildBundledPythonCommand } from "../local-runtime/process-runner.js";
import type { TrainingBackends } from "../local-runtime/training-backends.js";
import { workerFingerprint } from "../local-runtime/worker-fingerprint.js";

// Test builds only. Reuse the locked adapter runtime and its data/model helpers.
const script = join(localRuntimePackageRoot(import.meta.url), "training/adapter/tests/sgd_fixture.py");
export const sgdTrainer: TrainingBackends["adapter"] = {
  id: "fixture-sgd",
  async fingerprint() {
    return createHash("sha256").update(await workerFingerprint("adapter/train")).update(await sha256File(script)).digest("hex");
  },
  train: job => job.runPython(buildBundledPythonCommand("-c", [
    "import runpy, sys; runpy.run_path(sys.argv[1], run_name='__main__')", script,
  ])),
};
