// Loaded with `node --import ./test/register.mjs`: lets plain Node (type stripping, no bundler)
// import the app's pure `.ts` modules, whose relative imports are extensionless like Vite expects.
import { register } from "node:module";

register("./resolve-ts.mjs", import.meta.url);
