# B206: exact native tail, pending restore scope and ring publication

Reviewed isolated changes from `807d1a8`, `0e06937` and `371172e` on B205.

* Native placed allocation matures qualified returns and reserves a never-issued
  tail before zero-spare retirement, preferring live backing. Surplus detached
  owners are released outside the pool lock while capacity remains charged.
  Previously issued ranges remain excluded by `used_to`; neither alias safety
  nor OS commitment credit is inferred. Hydra's general recycled placement is
  not a compatible proof of placed-resource reuse here.
* The exclusive restore permit exposes its planned partial union only when it
  retains per-level lineage. Pending null demands preflight the union including
  packed siblings and recheck the captured scope. This is source commitment
  metadata, not completed mapping or initialized/sampleable coverage. Permit
  drop clears it; failed/quarantined owners refuse, and absent lineage uses
  whole-source preflight. Native submission still independently validates and
  joins actual accepted transfer ownership.
* Finite CPU unlink, rotation publication, cursor/chain writes and post-native
  record readback require the exact backing occurrence where applicable.
  Original native tag/release/ResetX callbacks remain outside the lease. After
  irrevocable claim, lost publication is terminal rather than replaying native
  acquisition. This does not prove arbitrary native callback lifetime, reset
  ABI, physical relocation or universal all-busy progress.

Five new exact regressions are included in the audited CPU manifest. Combined
validation and candidate integrity must be verified for this exact revision
before publication. All seven hard gates remain closed; no new milestone or
physical performance claim is made.
