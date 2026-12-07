# B200: required fallback payload ownership

The required ordinary fallback now detiles a fresh snapshot directly
into the retained per-occurrence copy source rather than writing the
persistent staging mirror and then copying that complete payload.
The mirror remains allocated and its previous metadata remains valid
for those bytes. This change does not claim to remove its commitment.

The existing bounded mirrorless allocation path remains bounded.
Buffered fallback retains its existing capture and allocation policy,
including larger sizes, existing ring reuse, and legacy shared
allocations. Exact source identity must be checked before the local
owner is pinned to the list. Full native digest proof avoids allocation;
partial capture never proves digest reuse. Failed preparation drops
the unissued local owner.

The CPU fixture covers actual detile geometry, distinct retained
payloads, unchanged mirror bytes, reuse without allocating, partial
proof refusal, and failed freeze. Physical transfer throughput and
native commitment are not measured. No hard gate changes.
