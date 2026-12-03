/**
 * Runs Python with the project's virtual environment when it exists, so npm
 * scripts work without activating the venv and on machines with no `python`.
 *
 * Lookup order: .venv (macOS/Linux, then Windows layout), then python3, then python.
 * Usage: node scripts/py.mjs <python args...>
 */
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const venvCandidates = [
  path.join(ROOT, ".venv", "bin", "python"),
  path.join(ROOT, ".venv", "Scripts", "python.exe"),
];

const venvPython = venvCandidates.find((p) => existsSync(p));
const candidates = venvPython ? [venvPython] : ["python3", "python"];
const args = process.argv.slice(2);

for (const cmd of candidates) {
  const res = spawnSync(cmd, args, { stdio: "inherit", cwd: ROOT });
  if (res.error?.code === "ENOENT") continue; // not installed, try the next one
  if (res.error) throw res.error;
  process.exit(res.status ?? 1);
}

console.error(
  "No Python found. Create the project venv first:\n" +
    "  python3 -m venv .venv && .venv/bin/pip install -r ml/requirements.txt",
);
process.exit(1);
