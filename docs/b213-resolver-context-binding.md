# B213: enclosing fix-up resolver context identity

Recovered the existing worker-1 patch into a separate worktree after
the worker revival failed; the original worker tree remains untouched.

The checked A resolver already selects the default context and binds
the calling thread's TLS context before walking the A chain and closing
pending fix-up work. Per-node planning previously reread the default
independently, allowing a mismatch between a node's selected context
and the enclosing traversal's captured finish context. The scoped
resolver now keeps the enclosing association through node planning,
native fallback returns, state emission checks and final finish entry.
The pending-only empty-chain route checks the same association.

This does not freeze live context mode or epoch, invent native object
lifetime, or inspect the context after close. Nested close may publish a
new pending flag; TLS restoration and the original clear-before-close
order are preserved. Unsupported unscoped compatibility retains its
previous behavior. A scoped contradiction after admission is terminal,
not replay through the original path.

Eighteen exact audited CPU regressions passed, including default/TLS
rebind refusal, nested restoration, pending-only finish, and existing
packed-state and sealed-chain tests. The native begin/close lifecycle
and caller lifetime proof remain unresolved. No gate is opened.
