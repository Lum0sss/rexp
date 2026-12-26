import { test } from "node:test";
import assert from "node:assert/strict";
import { isIpv6Literal, jumpHostError, maskReasonsPayload, validSshHost } from "../src/plugins/system/host-form.ts";

test("IPv6 literals: well-formed addresses pass", () => {
  for (const ok of [
    "::",
    "::1",
    "[::1]",
    "fe80::1",
    "2001:db8::8a2e:370:7334",
    "1:2:3:4:5:6:7:8",
    "[2001:db8:0:0:0:0:0:1]",
    "::ffff:192.0.2.1",
    "1:2:3:4:5:6:192.0.2.1",
  ]) {
    assert.ok(isIpv6Literal(ok), `accepts ${ok}`);
  }
});

test("IPv6 literals: ':::', several '::', too many groups and non-hex groups are rejected", () => {
  for (const bad of [
    ":::",
    "1:::2",
    "1::2::3",
    "::1::",
    "1:2:3:4:5:6:7:8:9",
    "1:2:3:4:5:6:7:8::",
    "::1:2:3:4:5:6:7:8",
    "1:2:3:4:5:6:7",
    "12345::1",
    "g::1",
    "fe80::zz",
    ":1",
    "1:",
    "::ffff:999.0.2.1",
    "node-a::1",
    "[::1",
    "fe80::1%eth0",
  ]) {
    assert.ok(!isIpv6Literal(bad), `rejects ${bad}`);
  }
});

test("SSH host and jump-host validation use the strict IPv6 rule", () => {
  assert.ok(validSshHost("gpu-01.example.com"));
  assert.ok(validSshHost("192.0.2.10"));
  assert.ok(validSshHost("[2001:db8::1]"));
  assert.ok(!validSshHost(":::"));
  assert.ok(!validSshHost("1::2::3"));
  assert.ok(!validSshHost("-oProxyCommand=x"));
  assert.ok(!validSshHost("root@h"));

  assert.equal(jumpHostError("bastion"), null);
  assert.equal(jumpHostError("ops@[2001:db8::1]:2222,bastion:22"), null);
  assert.match(jumpHostError("ops@[1::2::3]:22") ?? "", /1::2::3/);
  assert.notEqual(jumpHostError("[:::]"), null);
});

test("mask reasons: one per masked card; a cleared field resets to hardware_fault instead of keeping the stale reason", () => {
  assert.deepEqual(
    maskReasonsPayload([0, 3], { "0": "   ", "3": "hardware_fault:ecc", "5": "stale-for-unmasked-card" }),
    { "0": "hardware_fault", "3": "hardware_fault:ecc" }
  );
  assert.deepEqual(maskReasonsPayload([1], {}), { "1": "hardware_fault" }, "missing reason sent explicitly");
  assert.deepEqual(maskReasonsPayload([], { "0": "x" }), {});
});
