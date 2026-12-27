// ESM resolve hook: `../lib/fleet` → `../lib/fleet.ts` (or `…/index.ts`) for relative specifiers
// without an extension. Everything else (bare packages, `node:` builtins, explicit extensions) is
// passed through untouched.
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";

const HAS_EXT = /\.(?:[cm]?[jt]sx?|json)$/;

export async function resolve(specifier, context, nextResolve) {
  const relative = specifier.startsWith("./") || specifier.startsWith("../");
  if (relative && !HAS_EXT.test(specifier) && context.parentURL?.startsWith("file:")) {
    for (const suffix of [".ts", "/index.ts"]) {
      const url = new URL(specifier + suffix, context.parentURL);
      if (existsSync(fileURLToPath(url))) return nextResolve(url.href, context);
    }
  }
  return nextResolve(specifier, context);
}
