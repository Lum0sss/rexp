import { test } from "node:test";
import assert from "node:assert/strict";

// Minimal DOM stand-in: the helper only touches `document.body.style.overflow`.
const body = { style: { overflow: "" } };
(globalThis as unknown as { document: unknown }).document = { body };

const { bodyScrollLockCount, lockBodyScroll } = await import("../src/lib/body-scroll-lock.ts");

test("drawer + nested confirm unmounting together (drawer cleanup first) never leaves overflow hidden", () => {
  body.style.overflow = "auto";
  const unlockDrawer = lockBodyScroll();
  const unlockDialog = lockBodyScroll();
  assert.equal(body.style.overflow, "hidden");
  assert.equal(bodyScrollLockCount(), 2);
  // React runs the parent's (drawer's) cleanup before the child's (dialog's).
  unlockDrawer();
  assert.equal(body.style.overflow, "hidden", "the dialog still holds the lock");
  unlockDialog();
  assert.equal(body.style.overflow, "auto", "restored to the value before the first lock");
  assert.equal(bodyScrollLockCount(), 0);
});

test("unlock is idempotent: a double cleanup never releases another overlay's lock", () => {
  body.style.overflow = "";
  const a = lockBodyScroll();
  const b = lockBodyScroll();
  a();
  a();
  assert.equal(body.style.overflow, "hidden");
  assert.equal(bodyScrollLockCount(), 1);
  b();
  assert.equal(body.style.overflow, "");
  assert.equal(bodyScrollLockCount(), 0);
});
