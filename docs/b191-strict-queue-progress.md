# B191 — strict queue progress, ownership and reentrant completion

B190 reserved exact queue positions before recording capture, but its
caller-driven lane still depended on a later caller or the late helper
actually running it. The helper may be recycling lists or entering host
work. Also, a native landing callback cannot safely enter the queue
consumer inline while holding a host submission or landing lock.

The real relay landing tail now sends an independent sticky notification
after the CPU effects, exact receipt publication, and clearing the
settling state. The non-relay settling tail also notifies. The notification
does not acquire the lane or host locks. A strict-only progress
dispatcher consumes the atomic request and unpark token; a notification
before thread registration or between the final flag check and park
cannot be lost. It wakes the existing asynchronous lane, or requests a
caller-driven lane pass using its existing single-consumer ownership.
If a manual consumer is active, the request is incorporated into its
next pass. The relay/late-helper threads never execute the lane inline.
CPU fence signals and completed thin translation likewise notify rather
than recursively driving host work. Strict independent helper/dispatcher
creation failures fail closed rather than leaving admitted work stuck.

The strict Execute ABI takes the reservation before host initialization
or detachment; an absent host, empty captured payload for a nonempty
valid submission, missing detached prefix/thin recording or missing
nonempty native receipt is not a successful queue call. Capture claims
and publication now change atomically under the admission lock. The
exact slot has Capturing, Ready, Consumed and Abandoned states. A
producer dropped before publication marks the lane terminal and wakes
the dispatcher, even if an earlier unmet wait would prevent that slot
from reaching the head. The original obligation is not decremented or
turned into an empty successful submission. The consumer takes a Ready
payload exactly once; duplicate or abandoned consumption is refused.
The capture scope cannot move to a thread with a different local depth.

The actual strict Run and folded Lists consumer checks all preceding
native and signal receipts, not just signals, before preparing the next
recording. The old immediate relay-admitted Signal path is preserved for
ring pressure: exact predecessor ownership remains visible, and any
abandoned accepted signal wakes the lane and fails closed when checked.
A same-number fence signal does not establish the lost producer's
completion. Strict present copies use the existing synchronous
fence-confirmed copy path because the asynchronous present's private
receipt is not returned to the title queue. This establishes native copy
and callback completion before a following strict queue operation, not
physical display scanout. Compatibility presents still use the original
asynchronous selection.

Scoped no-inline guards around actual host submit/settle and the
caller-driven consumer prevent nested strict calls from recursively
executing or draining the lane or waiting for its backpressure. Nested
calls can publish their own valid detached jobs, then notify. A reentrant
blocking fence request for an unmet value returns E_NOTIMPL instead of
trying to acquire the native submission lock recursively. Already-met
fences and asynchronous event registration remain valid. Null strict
queue calls fail/refuse rather than bypassing the admission contract.

This is deliberately conservative: strict native receipt serialization
and synchronous present copies may reduce overlap and throughput. No
default compatibility path or admission constant is enabled. A callback
requiring its own queued successor to complete before returning is not
supported; its blocking fence wait is explicitly refused. Arbitrary
concurrent recording/reset/release, complete per-cut original recording
coverage, original command-position packet/fix-up/state equivalence,
external synchronous consumers racing the manual lane, unannounced CPU
memory changes with no progress notification, actual native display
behavior and GPU performance remain separate closure blockers.

Validation is CPU-only using individually exact audited tests on a
separate target directory. The real idle driver and signal receipt tests
exercise the notification and lane consumer without initializing D3D12.
The terminal reservation test observes the actual abandonment state and
refusal decision without invoking the process-aborting failure handler.
