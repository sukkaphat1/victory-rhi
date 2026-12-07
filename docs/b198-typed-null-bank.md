# B198: immutable typed null namespace

The B196 opt-in direct heap guard sent every invalid title resource index
to a generic 2D SRV (or raw twin). This is not a type-correct null for a
CBV, UAV, structured buffer, or a different texture dimension. Microsoft's
public D3D12 descriptor overview explicitly requires a compatible null
view type and valid numerical fields. Its Resource Binding specification
permits a zero-size CBV with a zero GPU address.

References:
- https://learn.microsoft.com/en-us/windows/win32/direct3d12/descriptors-overview#null-descriptors
- https://microsoft.github.io/DirectX-Specs/d3d/ResourceBinding.html

The shared shader/host layout reserves 1050 existing primary descriptor
slots below the permanent sentinel only when VICTORY_STATIC_HEAP_BOUNDS=1.
It maps the actual emitted SRV/UAV/CBV annotations to an immutable null
descriptor with matching shape, component type and structured stride
(4 through 2048 bytes). The shader carries invalid direct leaves through
their joins, then selects the exact typed null after any raw-twin
transformation. The bank is disjoint from all title/dynamic allocations
and ordinary descriptor writes. Valid indices and table-only paths keep
their existing calculation; unsupported annotations refuse translation.
The existing source/settings fingerprint distinguishes the translation.

No additional heap or resource payload is created, but the existing
physical heap sacrifices 1050 allocatable slots while opt-in is active.
Actual native null descriptor creation and device-specific format
compatibility have not been tested; D3D12 creation methods are void.
This does not prove arbitrary table offsets, every mixed-source case,
mutable static heap ordering, or physical GPU equivalence. The guard
remains default-disabled and all seven hard admission gates remain closed.

CPU validation covers the complete shared ordinal map, native descriptor
geometry without a device, disjoint allocation limits, and actual
fetched/picked shader lowering (including CPU DXIL validator when available).
