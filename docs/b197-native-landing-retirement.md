# B197 — healthy accepted native fence and exact late retirement

## Production dependencies

The shared host fence wait accepted an armed event and numeric fence
value but did not require device health or a nonregressing observed
value. A signal-only relay suffix could bypass the device check
performed for prefixes containing GPU flights. A late completion
marker carried an occurrence number but was not matched to the
specific retained flight's receipt object. Dynamic tables were also
released at the Run item before its subsequent deferred writes.

* All shared main host waits (ordinary synchronous submission,
  nonrelay settle, relay native wait, both relay fetch queues, card
  fetch and exact shader snapshot fetch) now require a healthy device,
  legal nonzero target, successful event, non-sentinel completion and
  nonregressing native observations. The wait receives the previously
  accepted observation for that fence; isolated fetches have already
  waited their predecessor. Main and fetch sequences refuse sentinel
  exhaustion rather than issuing a wrapping fence value.
* The relay tracks its observed high-water across waits, dequeue and
  landing. An accepted prefix must be covered by the observation
  used to select it, not a subsequent higher value. Health and
  monotonicity are rechecked at the CPU merge, callback, retirement,
  title signal and exact completion boundaries, including signal-only
  tails. The nonrelay path uses the same prefix proof after its real
  wait and before publishing effects.
* The actual Flight retains the same receipt Arc returned to the
  caller and the count of its accepted deferred writes. Validate the
  complete ordered prefix before touching title bytes: increasing
  native fence/occurrence numbers, all expected write items before
  the identical receipt marker, no orphan, duplicate, missing or
  foreign marker. Legacy untracked flights retain their original
  markerless shape; tracked owned present flights still require their
  exact marker. This is not a reconstructed global serial proxy.
* Retain the detached list, dynamic tables and allocator ticket
  through its actual readbacks and following deferred writes. Retire
  them once, on a healthy fence observation, before the exact marker
  or title fence signal. The strict synchronous route publishes
  FINISHED only after all CPU effects; it rechecks the native fence
  after shader copyback and the readback/store boundaries, including
  any additional exact fetch issued during copyback.

The native wait and prefix logic live in host/native_landing.rs to
remain under the host.rs source-size cap. No admission flag changes.

## Validation boundary

The CPU fixtures exercise the production accepted-wait predicate
and exact retained-prefix validator, rejecting a healthy-looking
numeric value after regression or device loss, missing write items,
same-number foreign receipt objects, premature/repeated markers,
invalid fence order and sentinel completion. Existing isolated
readback, shader, present and retirement regression fixtures remain
in the focused allowlist. Native waits, device loss and actual
descriptor/allocator reuse have not been exercised on a GPU.

This is conservative evidence, not atomic exclusion of asynchronous
device removal between a health query and CPU publication. The
failure path is terminal and does not publish an unproved completion;
it cannot roll back a CPU write already performed. The ordinary
shared shader merge still lacks general immutable per-occurrence
result data and exact publication proofs outside the prior admitted
bounded classes. No renderer milestone or runtime performance claim.
