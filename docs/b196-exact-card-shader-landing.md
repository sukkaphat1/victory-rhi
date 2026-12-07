# B196 — bounded native card shader preimage and postimage

B195's exact CPU-backed shader occurrence did not cover a card-resident
producer. The isolated synchronous card path still used the hash flags
to select a subsequent shared fetch and then performed a best-effort
merge. A strict retirement could therefore depend on an inferred
preimage and a merge that did not prove publication.

## Native producer path

The same strict single-recording, sole explicit declaration contract as
B195 now admits a card-resident ordinary Shadow, up to 4096 bytes within
one comparison piece. No native title/section/soft-view, picked writer,
mixed callback, reserved mapping, shader-heap, or timed multi-group
path is admitted. The actual CardPlan must identify the identical
retained shadow and exact original declaration, with no other range.

After card_before has enqueued the existing upload prelude, but before
issuing the original shader occurrence, use the existing synchronous
card fetch allocator/list and mapped buffer for a native copy of the
entire declared range. Signal and wait for that copy's own native fence,
verify device health, and freeze its bytes in bounded CPU memory.
Require those actual bytes to equal the historical CPU mirror and the
declaration's mapping and owner to remain current. A mismatch or
optional staging allocation refusal selects the original isolated
path before the shader commands execute. A reset/record/execute/signal
failure is terminal rather than reusing a potentially poisoned list.

After the original native occurrence's confirmed fence, repeat the
same native copy into the existing scratch, with its own checked
signal/wait/device-health proof. The fetch is unconditional, not
selected by hash flags. The original submission mutex excludes later
native sends and the previous relay flights have settled. Each fetch
is its own direct queue ExecuteCommandLists boundary, as the existing
card_back fetch does; buffer states decay at that boundary. The
allocator cannot be reset until the actual copy fence completes.

The confirmed preimage and immutable postimage are now independently
owned bytes. Exact publication checks the original private mapping,
sole pending occurrence and current CPU mirror, rechecks after guard
preparation, uses checked kernel writes for changed bytes, preserves
the existing card-wins conflict policy, marks only the trimmed merged
interval dirty for the existing resend/rehash path, and releases the
original range only on success. A failed admitted postimage or write
cannot fall back to a legacy merge or retire successfully.

The exact pending CPU destination reservation is registered before the
preimage capture and remains through the original native issue,
postimage fetch, merge and callbacks. Existing CardPlan bookkeeping
and legacy unrelated uploads remain intact.

## Bounds and limits

The path reuses CARD_WORK's actual fetch list and mapped buffer, with
at most one new 4096-byte logical staging allocation if the existing
scratch cannot hold the range. No new full native mirror or whole
shadow snapshot. The additional CPU byte copies are bounded by the
4096-byte declaration. It intentionally trades two isolated native
copy/fence boundaries for explicit evidence on the narrow strict path;
this is not a performance or general async-relay admission claim.

CPU fixtures simulate actual pre/post bytes at the exact publication
boundary. Native execution, fence/state behavior and performance have
not been exercised. Arbitrary larger/shared card ranges, mixed
producers, aliases, unknown writers and asynchronous shader landing
remain outside this proof. Unsupported candidates keep their original
isolated behavior and are not claimed exact. Default compatibility
mode is unchanged. No gate or original milestone is declared closed.
