# B200: bounded exact fence landing observation

The optional ring-pressure assist can retain unknown original outer
locks. An ordinary timed Condvar wait does not bound initial phase
mutex acquisition or its reacquisition when the timeout expires.
This also affects B199's reserve-only fence dependency.

FenceLandingWait::wait_until now uses only phase try_lock and yields
while pending or contended, checking the caller's deadline after each
unsuccessful observation. Abandonment, poison or timeout returns false;
only the exact receipt's Landed phase returns true. An already-landed
receipt immediately observable at an expired deadline remains valid,
as before. The producer's fence publication, phase transitions and
unbounded wait/Condvar notification are unchanged. There is no new
lock acquisition spanning native calls, no fabricated fence or
allocator completion, and no new admission gate.

The CPU fixtures hold the phase mutex across the entire bounded
observation and require refusal before releasing it, then verify
actual subsequent landing; abandoned and poisoned receipts refuse
without changing the actual fence value. The existing exact-fence
tests remain in the allowlist. This bounds mutex-related waiting,
not OS scheduling latency or arbitrary title-side all-busy progress.
