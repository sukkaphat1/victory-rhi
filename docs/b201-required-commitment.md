# B201: required upload commitment and reuse

Optional native placed buffer growth now uses the speculative commit
admission for the 64 MiB heap when the caller's exact resource is
ExistingRequired. Existing tail reuse is unchanged, as are explicit
bounded policies and the exact committed fallback. Policy refusal is
not a driver failure or a growth cooldown.

Required ordinary texture freezing first attempts an existing ring
or exact already-committed staging slice, with a retained owner.
Unissued pooled sources are returned locally; issued sources remain
pinned until list retirement. The settled sole-native fallback uses
the existing cumulative required-upload allowance at the actual
allocation boundary, never unbounded growth after a settled refusal.
Fresh settled geometry is recording-local, so no redundant persistent
mirror consumes the allowance. Explicit geometry provenance preserves
the bounded policy of preexisting mirrorless cache entries.

Paired and nonsettled fallback retain compatible legacy allocation
where appropriate; no unconditional allocation or physical headroom
guarantee is claimed. CPU tests cover policy refusal, concurrent
reservation, existing-only reuse, cumulative allocation routing and
geometry provenance. Physical GPU behavior remains unvalidated.
