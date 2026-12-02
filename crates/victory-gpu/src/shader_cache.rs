//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by the translator
//! (the BLAKE3 of its sources) and its settings, so a changed translator
//! never serves an old translation. Entries go through
//! `victory-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`TranslatedShader`]: changes to its
//! host shader or sparse descriptor proof must be reflected in `encode` and
//! `decode` (older entries are ignored).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use victory_pipeline::{Cache, Converter};
use victory_shader::emit::{HostShader, StaticSampler, TranslatedShader, UserData};
use victory_shader::resource::{Role, RootIndexedView, Source, SparseReadContract, SparseSrvUse};
use victory_shader::{HwStage, ResourceType, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    #[cfg(windows)]
    crate::pipeline::samplers::use_folder(dir.with_file_name("pipelines"));
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// What identifies a translation beside its container: the translator
/// (the BLAKE3 of its sources, `build.rs`), the settings it runs with, and
/// what it was told of the host. Not our executable: a rebuild of anything
/// else used to translate every shader again.
fn build() -> [u8; 32] {
    // The view heap's null slot differs by host GPU: a translation cached
    // without the clamp must not be served (`host_settings` below).
    crate::descriptor::host::probe_view_limit();
    static FIXED: OnceLock<Vec<u8>> = OnceLock::new();
    let fixed = FIXED.get_or_init(|| {
        let limit = victory_shader::emit::loop_limit();
        if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut bytes = env!("VICTORY_TRANSLATOR").as_bytes().to_vec();
        bytes.extend_from_slice(&limit.to_le_bytes());
        // Which group barriers wait is part of the translation too.
        bytes.push(victory_shader::emit::group_sync());
        // So are the switches that pick the form of a wave64 program:
        // without them here a run with `VICTORY_WAVE_WIDE=0` was
        // served the translations an earlier run of the same
        // executable had cached with the switch unset.
        for name in [
            "VICTORY_WAVE_WIDE",
            "VICTORY_WAVE_DEEP_SKIPS",
            "VICTORY_WAVE_OWN_BITS",
            "VICTORY_WAVE_LOCAL",
            "VICTORY_F16_NEAREST",
            "VICTORY_FILTER_3D",
            "VICTORY_HELPER_OWN",
            "VICTORY_FIRSTLANE_OWN",
            "VICTORY_FIRST_HALF",
            "VICTORY_STRICT_JOINS",
            "VICTORY_MESH_OUTPUT_STRICT",
            "VICTORY_BVH_FENCES",
            "VICTORY_BVH_BOUNDS",
            "VICTORY_LDS_LOOP_ATOMICS",
            "VICTORY_LDS_BOUNDS",
        ] {
            bytes.extend_from_slice(name.as_bytes());
            bytes.push(b'=');
            if let Some(value) = std::env::var_os(name) {
                bytes.extend_from_slice(value.as_encoded_bytes());
            }
            bytes.push(0);
        }
        // So is whether pixel programs keep the console's early depth test
        // (`VICTORY_EARLY_DEPTH=1`): only while it is on, so that the
        // translations cached without it are still served without it.
        if victory_shader::emit::early_depth() {
            tracing::info!(
                "VICTORY_EARLY_DEPTH=1: pixel programs whose console code tests depth before them get the host's early depth-stencil test"
            );
            bytes.extend_from_slice(b"VICTORY_EARLY_DEPTH=1");
            bytes.push(0);
        }
        // And which clean-up passes ran over the translated code.
        bytes.extend_from_slice(&victory_shader::emit::shader_opt().to_le_bytes());
        bytes
    });
    let mut hash = blake3::Hasher::new();
    hash.update(fixed);
    for value in victory_shader::emit::host_settings() {
        hash.update(&value.to_le_bytes());
    }
    *hash.finalize().as_bytes()
}

fn stage_fingerprint(base: &[u8; 32], stage: HwStage) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(base);
    hash.update(&[match stage {
        HwStage::Vs => 0,
        HwStage::Ps => 1,
        HwStage::Ms => 2,
        HwStage::Cs => 3,
        HwStage::Ls => 4,
        HwStage::Hs => 5,
        HwStage::Es => 6,
        HwStage::Gs => 7,
    }]);
    *hash.finalize().as_bytes()
}

/// What tells one set of translations from another ([`build`]).
pub(crate) fn translation() -> [u8; 32] {
    build()
}

/// Puts the translation of `container` into the cache before any title asks
/// for it (`victory shaders`): whether it was there already, or why it does
/// not translate. The host is opened first, as a run does: what the card
/// can do decides the form of some programs.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    let _ = crate::host::host();
    let misses = MISSES.load(Ordering::Relaxed);
    let parsed = victory_shader::Container::parse(container).map_err(|e| e.to_string())?;
    let dxil = parsed.part(victory_shader::FourCC::DXIL)
        .or(parsed.part(victory_shader::FourCC::ACCC))
        .ok_or_else(|| "no DXIL part".to_owned())?;
    let mut stages: Vec<HwStage> = victory_shader::native_programs(dxil.data)
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|program| program.stage)
        .filter(|stage| matches!(stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))
        .collect();
    stages.sort_unstable();
    stages.dedup();
    if stages.is_empty() {
        return Err("container has no supported host shader stage".to_owned());
    }
    for stage in stages {
        host_shader_with_contract(container, stage)?;
    }
    // (Counts other threads' misses too: the caller only adds them up.)
    Ok(MISSES.load(Ordering::Relaxed) == misses)
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader_with_contract(
    container: &[u8],
    expected_stage: HwStage,
) -> Result<TranslatedShader, String> {
    let translate = |c: &[u8]| {
        victory_shader::emit::translate_with_contract_for_stage(c, expected_stage)
            .map_err(|e| e.to_string())
    };
    let shader = match CACHE.get() {
        Some(cache) => cached(cache, &build(), container, expected_stage, translate),
        None => translate(container),
    }?;
    if shader.host.stage != expected_stage {
        return Err(format!(
            "cached shader stage mismatch: expected {expected_stage:?}, got {:?}",
            shader.host.stage
        ));
    }
    // Its static samplers into the list every process makes them from.
    #[cfg(windows)]
    crate::pipeline::samplers::know(&shader.host.static_samplers);
    Ok(shader)
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation out. `ran` tells a miss from a hit.
struct Translate<F> {
    translate: F,
    expected_stage: HwStage,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<TranslatedShader, String>> Translate<F> {
    fn translate_stage(&self, container: &[u8]) -> Result<TranslatedShader, String> {
        let shader = (self.translate)(container)?;
        if shader.host.stage != self.expected_stage {
            return Err(format!(
                "shader stage mismatch: expected {:?}, got {:?}",
                self.expected_stage, shader.host.stage
            ));
        }
        Ok(shader)
    }
}

impl<F: Fn(&[u8]) -> Result<TranslatedShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        2
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = self.translate_stage(&input[32..]).map_err(anyhow::Error::msg)?;
        Ok(encode(&shader))
    }
}

fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    expected_stage: HwStage,
    translate: impl Fn(&[u8]) -> Result<TranslatedShader, String> + Send + Sync,
) -> Result<TranslatedShader, String> {
    let fingerprint = stage_fingerprint(build, expected_stage);
    let input = [&fingerprint[..], container].concat();
    let converter = Translate {
        translate,
        expected_stage,
        ran: AtomicBool::new(false),
    };
    for _ in 0..2 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        if let Some(shader) = std::fs::read(&path)
            .ok()
            .and_then(|b| decode(&b))
            .filter(|shader| shader.host.stage == expected_stage)
        {
            let (counter, what) = if converter.ran.load(Ordering::Relaxed) {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    converter.translate_stage(container)
}

const MAGIC: &[u8; 4] = b"VSH3";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &TranslatedShader) -> Vec<u8> {
    let h = &s.host;
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == h.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, h.dxil.len() as u32);
    out.extend(&h.dxil);
    word(&mut out, h.user_data.len() as u32);
    for u in &h.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, h.samplers.len() as u32);
    for sampler in &h.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, h.static_samplers.len() as u32);
    for t in &h.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&h.root_cbvs, &h.root_srvs, &h.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, h.root_indexed_views.len() as u32);
    for view in &h.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    // Exact per-access sparse-read proof. Only Source::Loaded, Resource/SRV
    // entries are emitted by the current conservative contract builder.
    word(&mut out, u32::from(s.sparse_read.complete));
    word(&mut out, s.sparse_read.uses.len() as u32);
    for use_ in &s.sparse_read.uses {
        word(&mut out, use_.site.0 as u32);
        word(&mut out, use_.site.1 as u32);
        match &use_.source {
            Source::Loaded { load, first } => {
                word(&mut out, 0);
                word(&mut out, load.0 as u32);
                word(&mut out, load.1 as u32);
                word(&mut out, u32::from(*first));
            }
            _ => {
                word(&mut out, u32::MAX);
                word(&mut out, 0);
                word(&mut out, 0);
                word(&mut out, 0);
            }
        }
        word(&mut out, match use_.role { Role::Resource => 0, Role::Sampler => 1 });
        word(&mut out, u32::from(use_.table_slot));
        word(&mut out, u32::from(use_.user_data));
        word(&mut out, use_.base_register);
        word(&mut out, use_.table_offset_dwords);
        word(&mut out, if use_.kind == ResourceType::Srv { 0 } else { u32::MAX });
        word(&mut out, u32::from(use_.dwords));
        word(&mut out, STAGES.iter().position(|&x| x == use_.stage).expect("known shader stage") as u32);
        word(&mut out, u32::from(use_.read_only));
    }
    // Mesh emulation (`victory_shader::emit::MeshEmu`), only when there is
    // one: an entry without it reads as before.
    if let Some(emu) = &h.mesh_emu {
        let l = &emu.layout;
        for value in [
            l.max_vertices,
            l.max_primitives,
            l.vertex_row0,
            l.vertex_dwords,
            l.prim_row0,
            l.prim_dwords,
        ] {
            word(&mut out, value);
        }
        word(&mut out, emu.vs.len() as u32);
        out.extend(&emu.vs);
    }
    out
}

fn decode(bytes: &[u8]) -> Option<TranslatedShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let complete = match r.word()? {
        0 => false,
        1 => true,
        _ => return None,
    };
    let n = r.word()? as usize;
    if n > 65_536 {
        return None;
    }
    let mut uses = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        let site = (r.word()? as usize, r.word()? as usize);
        let source_tag = r.word()?;
        let load = (r.word()? as usize, r.word()? as usize);
        let first = u8::try_from(r.word()?).ok()?;
        let source = match source_tag {
            0 => Source::Loaded { load, first },
            _ => return None,
        };
        let role = match r.word()? {
            0 => Role::Resource,
            1 => Role::Sampler,
            _ => return None,
        };
        let table_slot = u8::try_from(r.word()?).ok()?;
        let user_data = u8::try_from(r.word()?).ok()?;
        let base_register = r.word()?;
        let table_offset_dwords = r.word()?;
        let kind = match r.word()? {
            0 => ResourceType::Srv,
            _ => return None,
        };
        let dwords = u8::try_from(r.word()?).ok()?;
        if dwords != 8 {
            return None;
        }
        let stage = *STAGES.get(r.word()? as usize)?;
        let read_only = match r.word()? {
            0 => false,
            1 => true,
            _ => return None,
        };
        uses.push(SparseSrvUse {
            site,
            source,
            role,
            table_slot,
            user_data,
            base_register,
            table_offset_dwords,
            kind,
            dwords,
            stage,
            read_only,
        });
    }
    if !complete && !uses.is_empty() {
        return None;
    }
    if uses.iter().any(|use_| use_.stage != stage) {
        return None;
    }
    let mesh_emu = if r.0.is_empty() {
        None
    } else {
        let layout = victory_shader::emit::MeshLayout {
            max_vertices: r.word()?,
            max_primitives: r.word()?,
            vertex_row0: r.word()?,
            vertex_dwords: r.word()?,
            prim_row0: r.word()?,
            prim_dwords: r.word()?,
        };
        Some(victory_shader::emit::MeshEmu { layout, vs: r.list()? })
    };
    r.0.is_empty().then_some(TranslatedShader {
        host: HostShader {
            stage,
            dxil,
            user_data,
            samplers,
            static_samplers,
            root_cbvs,
            root_srvs,
            root_uavs,
            root_indexed_views,
            mesh_emu,
        },
        sparse_read: SparseReadContract { complete, uses },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader() -> TranslatedShader {
        TranslatedShader {
            host: HostShader {
                stage: HwStage::Ps,
                dxil: b"DXBC and the rest".to_vec(),
                user_data: vec![UserData {
                    index: 8,
                    slot: 1,
                    root: RootType::Table,
                    dword: 0,
                }],
                samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
                static_samplers: vec![StaticSampler::from_words([
                    0x400,
                    0xc0_0000,
                    0x18f0_0000,
                    0,
                ])],
                root_cbvs: vec![2],
                root_srvs: vec![0, 3],
                root_uavs: vec![1],
                root_indexed_views: vec![RootIndexedView {
                    table_slot: 1,
                    constant_slot: 2,
                    constant_dword: 3,
                    byte_offset: 32,
                    shift: 5,
                }],
                mesh_emu: Some(victory_shader::emit::MeshEmu {
                    layout: victory_shader::emit::MeshLayout {
                        max_vertices: 64,
                        max_primitives: 126,
                        vertex_row0: 0,
                        vertex_dwords: 12,
                        prim_row0: 3,
                        prim_dwords: 4,
                    },
                    vs: b"DXBC of a vertex shader".to_vec(),
                }),
            },
            sparse_read: SparseReadContract::default(),
        }
    }

    fn shader_with_sparse_contract() -> TranslatedShader {
        let mut shader = shader();
        shader.host.root_indexed_views.clear();
        shader.sparse_read = SparseReadContract {
            complete: true,
            uses: vec![SparseSrvUse {
                site: (1, 2),
                source: Source::Loaded { load: (3, 4), first: 0 },
                role: Role::Resource,
                table_slot: 1,
                user_data: 2,
                base_register: 4,
                table_offset_dwords: 8,
                kind: ResourceType::Srv,
                dwords: 8,
                stage: HwStage::Ps,
                read_only: true,
            }],
        };
        shader
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &build, container, HwStage::Ps, translate), Ok(shader()));
        assert_eq!(cached(&cache, &build, container, HwStage::Ps, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, HwStage::Ps, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH2 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, HwStage::Ps, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, HwStage::Ps, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Failures are not stored.
        let fail = |_: &[u8]| Err::<TranslatedShader, _>("unsupported".to_owned());
        assert!(cached(&cache, &build, b"other", HwStage::Ps, fail).is_err());
    }

    #[test]
    fn same_container_has_independent_cold_and_warm_stage_entries() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [11; 32];
        let container = b"one combined container";
        let runs = AtomicU64::new(0);
        let mut vertex = shader();
        vertex.host.stage = HwStage::Vs;
        vertex.host.dxil = b"vertex DXIL".to_vec();
        let pixel = shader_with_sparse_contract();
        let vs = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(vertex.clone())
        };
        let ps = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(pixel.clone())
        };
        assert_eq!(cached(&cache, &build, container, HwStage::Vs, vs), Ok(vertex.clone()));
        assert_eq!(cached(&cache, &build, container, HwStage::Ps, ps), Ok(pixel.clone()));
        assert_eq!(cached(&cache, &build, container, HwStage::Ps, ps), Ok(pixel.clone()));
        assert_eq!(cached(&cache, &build, container, HwStage::Vs, vs), Ok(vertex.clone()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A validly encoded vertex result at the pixel key must be a miss,
        // even though it passes the ordinary payload decoder.
        let pixel_file = walk(dir.path()).into_iter()
            .find(|path| std::fs::read(path).ok().and_then(|b| decode(&b)) == Some(pixel.clone()))
            .unwrap();
        std::fs::write(pixel_file, encode(&vertex)).unwrap();
        assert_eq!(cached(&cache, &build, container, HwStage::Ps, ps), Ok(pixel.clone()));
        assert_eq!(cached(&cache, &build, container, HwStage::Ps, ps), Ok(pixel.clone()));
        assert_eq!(cached(&cache, &build, container, HwStage::Vs, vs), Ok(vertex.clone()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // A translator that returns the wrong stage must not write an entry.
        assert!(cached(&cache, &build, b"wrong", HwStage::Ps, vs).is_err());
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let expected = shader_with_sparse_contract();
        let bytes = encode(&expected);
        assert_eq!(decode(&bytes), Some(expected));

        // A stage with no resource reads is still a proven-empty participant
        // in a draw-wide admission decision.
        let mut empty = shader();
        empty.host.root_indexed_views.clear();
        empty.sparse_read = SparseReadContract { complete: true, uses: Vec::new() };
        let empty_bytes = encode(&empty);
        assert_eq!(decode(&empty_bytes), Some(empty));

        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
        assert_eq!(decode(b"VSH1"), None);
        assert_eq!(decode(b"VSH2"), None);
    }

    #[test]
    fn every_native_stage_round_trips_and_stage_is_part_of_cache_identity() {
        for stage in STAGES {
            let mut shader = shader();
            shader.host.stage = stage;
            assert_eq!(decode(&encode(&shader)), Some(shader));
        }
        let mut wrong_stage = shader_with_sparse_contract();
        wrong_stage.sparse_read.uses[0].stage = HwStage::Vs;
        assert_eq!(decode(&encode(&wrong_stage)), None);
        assert_ne!(stage_fingerprint(&[0; 32], HwStage::Vs), stage_fingerprint(&[0; 32], HwStage::Ps));
    }
}
