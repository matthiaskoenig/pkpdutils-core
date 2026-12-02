// The memory of an instance: the whole 4 GiB of wasm32, and addresses above 2 GiB read unsigned.
//
// Every test takes an instance of its own, because a memory only grows. Growing reserves address
// space and touches nothing, so a memory of 2 GiB costs the pages the allocations above it write
// and not 2 GiB of resident memory.

import assert from "node:assert/strict";
import { test } from "node:test";

import { createRuntime } from "../loader.mjs";
import { batchRequest, request, wasmBytes } from "./helpers.mjs";

/** The size of a page of a wasm memory. */
const PAGE = 65536;

/** The pages of 2 GiB, where an address of an `i32` turns negative. */
const PAGES_2GIB = 2 ** 31 / PAGE;

/** The pages of 4 GiB, the whole address space of wasm32. */
const PAGES_4GIB = 2 ** 32 / PAGE;

test("the memory of the module declares no maximum below 4 GiB", async () => {
  const runtime = await createRuntime({ module: wasmBytes() });
  const memory = runtime.memory;
  memory.grow(PAGES_4GIB - memory.buffer.byteLength / PAGE);
  assert.equal(memory.buffer.byteLength, 2 ** 32);
});

test("a request and an answer above 2 GiB of the memory read back", async () => {
  const runtime = await createRuntime({ module: wasmBytes() });
  const small = runtime.analyze(batchRequest(3));
  // the memory grows to 2 GiB behind the back of the allocator, which grows it further for
  // anything it cannot place below: the request and the answer of a batch of some megabytes
  // land above 2^31, where an `i32` read signed is negative
  runtime.memory.grow(PAGES_2GIB - runtime.memory.buffer.byteLength / PAGE);
  const rows = 20000;
  const answer = runtime.analyze(batchRequest(rows));
  const exports = runtime.instance.exports;
  assert.ok(exports.pkpd_output_ptr() < 0, "the export is an i32, negative above 2 GiB");
  assert.ok(exports.pkpd_output_ptr() >>> 0 >= 2 ** 31, "the answer lies above 2 GiB");
  assert.equal(answer.header.n_rows, rows);
  for (const name of ["cmax", "auc_last", "thalf"]) {
    const column = answer.column(name);
    assert.equal(column.length, rows);
    // the rows of `batchRequest` are a function of their index, so the first three are the
    // three rows of the small batch, computed below 2 GiB
    assert.deepEqual(Array.from(column.subarray(0, 3)), Array.from(small.column(name)));
  }
  // and the instance still answers a small request afterwards
  assert.equal(runtime.analyze(request()).column("cmax")[0], 8);
});
