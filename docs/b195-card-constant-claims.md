# B195: recorded dynamic constant slot claims

The optional legacy card-steps path previously recorded a raw guest heap
address and a dynamic index in a Fill. The later descriptor update silently
did nothing if the heap no longer existed. The step was nevertheless marked
as taken. An accepted rewrite also left the slot showing a pooled temporary
buffer after landing.

The ordinary table recorder now records a weakly indexed, exact Arc claim
after publishing its original constant descriptor. The recording retains
the original resource, GPU address and upload reservation for restoration.
Claims are invalidated on descriptor writes, raw-twin changes and dynamic
allocation release; no claim allocation is made with card steps disabled.
The B194 recording owns the guest heap wrapper itself.

Only an exclusive single move-owned recording may use the constant rewrite.
Only complete aligned constant extents are qualified: unaligned or oversized
constants retain the CPU fill, because the native descriptor rounds its
size and raw twin. All chosen slot destinations must be distinct, active,
unsealed dynamic slots in the original heap instance, with the exact live
claim and valid intermediate extent. Preflight refusal occurs before any
descriptor mutation or producer recording. A later contradiction is
terminal, not a skipped fill or partial fallback. The intermediate read
state includes CBV and raw SRV access. After its exact relay landing, the
recording's original binding is restored before the intermediate can be
reused. The opt-in path retains both descriptor resources while needed.

This narrows an existing experimental compatibility path; it does not
prove arbitrary out-of-range bindless heap reads, all raw guest writes,
general native state, or relocation. Strict relay does not use card steps.
No safety gate is opened. No GPU execution or performance result is claimed.
