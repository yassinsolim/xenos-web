// Builds the Rust core for the browser and puts it where Vite and the tests import it.
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../..", import.meta.url));
execFileSync(
  "cargo",
  ["build", "--release", "--quiet", "--locked", "-p", "xenos-wasm", "--target", "wasm32-unknown-unknown"],
  { cwd: root, stdio: "inherit" },
);
const out = `${root}/web/src/wasm`;
mkdirSync(out, { recursive: true });
copyFileSync(`${root}/target/wasm32-unknown-unknown/release/xenos_wasm.wasm`, `${out}/xenos.wasm`);
console.log(`xenos.wasm: ${(statSync(`${out}/xenos.wasm`).size / 1024).toFixed(0)} KiB`);
