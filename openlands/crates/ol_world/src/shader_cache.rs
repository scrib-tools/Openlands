//! Composed WESL shader disk cache (`openlands/docs/specs/pipeline-warmup.md` §5.7, W8):
//! `<folder>/composed-shaders.bin`.
//!
//! Keeps composed WGSL strings and their linked module hashes across launches so warm starts skip
//! WESL parsing and linking (41–58 s summed over threads on start). Designed alongside
//! [`crate::driver_cache`] with the same integrity guarantees: versioned magic header, `blake3`
//! payload digest, atomic `.tmp` + rename write, size-cap reset, and staleness eviction after
//! [`EVICT_AFTER_UNUSED`] consecutive unused runs. `ol_world_bevy`'s `ComposedShaderCachePlugin`
//! bridges this Bevy-free store into `bevy_shader::ComposedShaders`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

const MAGIC: [u8; 8] = *b"OLSHDC\x00\x01";
/// Magic (8) + payload length (8) + blake3 digest (32).
const HEADER: usize = 8 + 8 + 32;

/// Consecutive runs an entry may go unused before it is evicted on save.
// tunables: const (stale-entry eviction threshold in composed-shader cache format)
pub const EVICT_AFTER_UNUSED: u32 = 40;

/// One persisted composed shader entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComposedEntry {
    pub wgsl: String,
    pub modules: Vec<(String, u128)>,
    /// Number of consecutive runs this entry has not been used.
    pub unused: u32,
}

/// Result of reading [`ShaderCacheFile`].
#[derive(Debug)]
pub enum Read {
    /// No file on disk yet.
    Missing,
    /// Valid file decoded into `(key, entry)` pairs.
    Stored(Vec<(u128, ComposedEntry)>),
    /// File could not be used; the next save overwrites it.
    Dropped(String),
}

/// Result of writing [`ShaderCacheFile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Written {
    /// Written atomically to disk.
    Stored {
        bytes: usize,
        entries: usize,
    },
    /// Encoded payload exceeded `max_bytes`; any old file was removed so the next run starts fresh.
    OverLimit,
}

/// The `blake3` digest stored in the header.
#[must_use]
pub fn digest(data: &[u8]) -> [u8; 32] {
    *blake3::hash(data).as_bytes()
}

fn array<const N: usize>(bytes: &[u8], at: usize) -> [u8; N] {
    let mut out = [0; N];
    out.copy_from_slice(&bytes[at..at + N]);
    out
}

/// File handle for `<folder>/composed-shaders.bin`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderCacheFile {
    path: PathBuf,
}

impl ShaderCacheFile {
    /// Cache file at `<folder>/composed-shaders.bin`.
    #[must_use]
    pub fn new(folder: &Path) -> Self {
        Self {
            path: folder.join("composed-shaders.bin"),
        }
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Reads and validates the file. Any corruption, version mismatch, or size-limit excess yields
    /// [`Read::Dropped`].
    #[must_use]
    pub fn read(&self, max_bytes: u64) -> Read {
        let len = match fs::metadata(&self.path) {
            Ok(meta) => meta.len(),
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Read::Missing,
            Err(e) => return Read::Dropped(e.to_string()),
        };
        if len > max_bytes.saturating_add(HEADER as u64) {
            return Read::Dropped("over the size limit".into());
        }
        match fs::read(&self.path) {
            Ok(file) => decode_file(&file).map_or_else(|why| Read::Dropped(why.into()), Read::Stored),
            Err(e) => Read::Dropped(e.to_string()),
        }
    }

    /// Encodes and writes `entries` atomically via `.tmp` + rename.
    ///
    /// If the encoded payload exceeds `max_bytes`, removes any existing file and returns
    /// [`Written::OverLimit`].
    pub fn write(&self, entries: &[(u128, ComposedEntry)], max_bytes: u64) -> io::Result<Written> {
        let payload = encode_payload(entries);
        if payload.len() as u64 > max_bytes {
            return match fs::remove_file(&self.path) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
                _ => Ok(Written::OverLimit),
            };
        }
        let hash = digest(&payload);
        if let Some(folder) = self.path.parent() {
            fs::create_dir_all(folder)?;
        }
        let temp = self.path.with_extension("tmp");
        let stored = File::create(&temp).and_then(|mut file| {
            file.write_all(&MAGIC)?;
            file.write_all(&(payload.len() as u64).to_le_bytes())?;
            file.write_all(&hash)?;
            file.write_all(&payload)?;
            // Closed before rename: Windows refuses to move an open file.
            file.sync_all()
        });
        stored
            .and_then(|()| fs::rename(&temp, &self.path))
            .inspect_err(|_| _ = fs::remove_file(&temp))?;
        Ok(Written::Stored {
            bytes: HEADER + payload.len(),
            entries: entries.len(),
        })
    }
}

struct BookEntry {
    wgsl: String,
    modules: Vec<(String, u128)>,
    /// Unused run count loaded from disk (`0` for newly inserted entries).
    base_unused: u32,
    /// `true` once hit or inserted during this run (resets saved `unused` to `0`).
    touched: bool,
}

/// In-memory table tracking hits, misses, new entries, and per-run aging for eviction.
#[derive(Default)]
pub struct ShaderCacheBook {
    entries: HashMap<u128, BookEntry>,
    hits: u64,
    misses: u64,
    puts: u64,
}

impl ShaderCacheBook {
    /// Creates a book populated with entries read from disk.
    #[must_use]
    pub fn from_entries(entries: Vec<(u128, ComposedEntry)>) -> Self {
        let map = entries
            .into_iter()
            .map(|(key, entry)| {
                (
                    key,
                    BookEntry {
                        wgsl: entry.wgsl,
                        modules: entry.modules,
                        base_unused: entry.unused,
                        touched: false,
                    },
                )
            })
            .collect();
        Self {
            entries: map,
            hits: 0,
            misses: 0,
            puts: 0,
        }
    }

    /// Looks up `key`, marking the entry touched on hit.
    pub fn get(&mut self, key: u128) -> Option<(&str, &[(String, u128)])> {
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.touched = true;
            self.hits += 1;
            Some((&entry.wgsl, &entry.modules))
        } else {
            self.misses += 1;
            None
        }
    }

    /// Inserts or replaces a freshly composed shader for `key`.
    pub fn put(&mut self, key: u128, wgsl: String, modules: Vec<(String, u128)>) {
        self.entries.insert(
            key,
            BookEntry {
                wgsl,
                modules,
                base_unused: 0,
                touched: true,
            },
        );
        self.puts += 1;
    }

    /// Builds the sorted entry list to write to disk, advancing `unused` by 1 for untouched
    /// entries and evicting entries that reach [`EVICT_AFTER_UNUSED`].
    ///
    /// Returns `(entries_to_write, evicted_count)`. Calling this multiple times within one run
    /// produces the same `unused` counts (one run ages untouched entries at most once).
    #[must_use]
    pub fn prepare_save(&self) -> (Vec<(u128, ComposedEntry)>, usize) {
        let mut out = Vec::with_capacity(self.entries.len());
        let mut evicted = 0;
        for (&key, entry) in &self.entries {
            let unused = if entry.touched {
                0
            } else {
                entry.base_unused.saturating_add(1)
            };
            if unused >= EVICT_AFTER_UNUSED {
                evicted += 1;
                continue;
            }
            out.push((
                key,
                ComposedEntry {
                    wgsl: entry.wgsl.clone(),
                    modules: entry.modules.clone(),
                    unused,
                },
            ));
        }
        out.sort_unstable_by_key(|(key, _)| *key);
        (out, evicted)
    }

    /// `true` if any loaded entry was not touched in this run (so saving advances its age or evicts it).
    #[must_use]
    pub fn has_aging_changes(&self) -> bool {
        self.entries.values().any(|entry| !entry.touched)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[must_use]
    pub fn hits(&self) -> u64 {
        self.hits
    }

    #[must_use]
    pub fn misses(&self) -> u64 {
        self.misses
    }

    #[must_use]
    pub fn puts(&self) -> u64 {
        self.puts
    }
}

fn encode_payload(entries: &[(u128, ComposedEntry)]) -> Vec<u8> {
    let mut sorted: Vec<usize> = (0..entries.len()).collect();
    sorted.sort_unstable_by_key(|&i| entries[i].0);

    let mut out = Vec::new();
    let count = u32::try_from(sorted.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&count.to_le_bytes());
    for i in sorted.into_iter().take(count as usize) {
        let (key, entry) = &entries[i];
        out.extend_from_slice(&key.to_le_bytes());
        out.extend_from_slice(&entry.unused.to_le_bytes());
        write_str(&mut out, &entry.wgsl);
        let mod_count = u32::try_from(entry.modules.len()).unwrap_or(u32::MAX);
        out.extend_from_slice(&mod_count.to_le_bytes());
        for (name, hash) in entry.modules.iter().take(mod_count as usize) {
            write_str(&mut out, name);
            out.extend_from_slice(&hash.to_le_bytes());
        }
    }
    out
}

fn write_str(out: &mut Vec<u8>, text: &str) {
    let bytes = text.as_bytes();
    let len = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&bytes[..len as usize]);
}

fn decode_file(file: &[u8]) -> Result<Vec<(u128, ComposedEntry)>, &'static str> {
    if file.len() < HEADER || file[..8] != MAGIC {
        return Err("not a shader cache file of this version");
    }
    let payload_len = u64::from_le_bytes(array(file, 8));
    if payload_len != (file.len() - HEADER) as u64 {
        return Err("damaged: cut short");
    }
    let expected_digest: [u8; 32] = array(file, 16);
    let payload = &file[HEADER..];
    if digest(payload) != expected_digest {
        return Err("damaged: its hash differs");
    }
    decode_payload(payload)
}

fn decode_payload(mut cursor: &[u8]) -> Result<Vec<(u128, ComposedEntry)>, &'static str> {
    let count = read_u32(&mut cursor)? as usize;
    let mut entries = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        let key = read_u128(&mut cursor)?;
        let unused = read_u32(&mut cursor)?;
        let wgsl = read_str(&mut cursor)?;
        let mod_count = read_u32(&mut cursor)? as usize;
        let mut modules = Vec::with_capacity(mod_count.min(256));
        for _ in 0..mod_count {
            let name = read_str(&mut cursor)?;
            let hash = read_u128(&mut cursor)?;
            modules.push((name, hash));
        }
        entries.push((key, ComposedEntry { wgsl, modules, unused }));
    }
    if !cursor.is_empty() {
        return Err("damaged: trailing bytes");
    }
    Ok(entries)
}

fn take<'a>(cursor: &mut &'a [u8], len: usize) -> Result<&'a [u8], &'static str> {
    if cursor.len() < len {
        return Err("damaged: truncated entry");
    }
    let (head, rest) = cursor.split_at(len);
    *cursor = rest;
    Ok(head)
}

fn read_u32(cursor: &mut &[u8]) -> Result<u32, &'static str> {
    let bytes: [u8; 4] = take(cursor, 4)?.try_into().map_err(|_| "damaged")?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u128(cursor: &mut &[u8]) -> Result<u128, &'static str> {
    let bytes: [u8; 16] = take(cursor, 16)?.try_into().map_err(|_| "damaged")?;
    Ok(u128::from_le_bytes(bytes))
}

fn read_str(cursor: &mut &[u8]) -> Result<String, &'static str> {
    let len = read_u32(cursor)? as usize;
    let bytes = take(cursor, len)?;
    std::str::from_utf8(bytes)
        .map(str::to_owned)
        .map_err(|_| "damaged: invalid utf-8")
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMIT: u64 = 64 * 1024;

    fn sample_entries() -> Vec<(u128, ComposedEntry)> {
        vec![
            (
                0xdead_beef_cafe_babe_0123_4567_89ab_cdef,
                ComposedEntry {
                    wgsl: "@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }".into(),
                    modules: vec![
                        ("bevy_pbr::utils".into(), 0x1111_2222_3333_4444_5555_6666_7777_8888),
                        ("/shaders/root.wesl".into(), 0xaaaa_bbbb_cccc_dddd_eeee_ffff_0000_1111),
                    ],
                    unused: 3,
                },
            ),
            (
                42,
                ComposedEntry {
                    wgsl: "@compute @workgroup_size(1) fn main() {}".into(),
                    modules: vec![],
                    unused: 0,
                },
            ),
        ]
    }

    #[test]
    fn shader_cache_round_trip() {
        let folder = tempfile::tempdir().expect("temp folder");
        let file = ShaderCacheFile::new(folder.path());
        assert!(matches!(file.read(LIMIT), Read::Missing));

        let entries = sample_entries();
        let Written::Stored { entries: count, .. } = file.write(&entries, LIMIT).expect("write") else {
            panic!("expected stored");
        };
        assert_eq!(count, 2);

        let Read::Stored(mut decoded) = file.read(LIMIT) else {
            panic!("expected stored");
        };
        let mut expected = entries;
        expected.sort_unstable_by_key(|(k, _)| *k);
        decoded.sort_unstable_by_key(|(k, _)| *k);
        assert_eq!(decoded, expected);

        let names: Vec<_> = fs::read_dir(folder.path())
            .expect("dir")
            .flatten()
            .map(|e| e.file_name())
            .collect();
        assert_eq!(names, ["composed-shaders.bin"], "no .tmp file left behind");
    }

    #[test]
    fn shader_cache_rejects_every_single_byte_corruption_and_truncation() {
        let folder = tempfile::tempdir().expect("temp folder");
        let file = ShaderCacheFile::new(folder.path());
        file.write(&sample_entries(), LIMIT).expect("write");
        let whole = fs::read(file.path()).expect("readable");

        for (at, _) in whole.iter().enumerate() {
            let mut flipped = whole.clone();
            flipped[at] ^= 1;
            fs::write(file.path(), flipped).expect("write flipped");
            assert!(
                matches!(file.read(LIMIT), Read::Dropped(_)),
                "bit flip at byte {at} must be rejected"
            );

            fs::write(file.path(), &whole[..at]).expect("write truncated");
            assert!(
                matches!(file.read(LIMIT), Read::Dropped(_)),
                "truncation at byte {at} must be rejected"
            );
        }

        // Next write repairs the file.
        file.write(&sample_entries(), LIMIT).expect("rewrite");
        assert!(matches!(file.read(LIMIT), Read::Stored(_)));
    }

    #[test]
    fn shader_cache_evicts_entries_unused_for_40_runs_and_rescues_touched() {
        let folder = tempfile::tempdir().expect("temp folder");
        let file = ShaderCacheFile::new(folder.path());

        let mut book = ShaderCacheBook::default();
        book.put(1, "fn stale() {}".into(), vec![]);
        book.put(2, "fn alive() {}".into(), vec![]);
        let (to_save, evicted) = book.prepare_save();
        assert_eq!(evicted, 0);
        file.write(&to_save, LIMIT).expect("initial write");

        // Simulate 39 subsequent runs where key 2 is touched and key 1 is never used.
        for run in 1..EVICT_AFTER_UNUSED {
            let Read::Stored(loaded) = file.read(LIMIT) else {
                panic!("run {run}: expected stored");
            };
            let mut book = ShaderCacheBook::from_entries(loaded);
            assert!(book.get(2).is_some(), "run {run}: key 2 hit");
            assert!(book.has_aging_changes());
            // Saving twice in one run must age key 1 only once.
            let (first_save, evicted_first) = book.prepare_save();
            let (second_save, evicted_second) = book.prepare_save();
            assert_eq!(first_save, second_save);
            assert_eq!((evicted_first, evicted_second), (0, 0));
            let stale = first_save.iter().find(|(k, _)| *k == 1).expect("still kept");
            let alive = first_save.iter().find(|(k, _)| *k == 2).expect("still kept");
            assert_eq!(stale.1.unused, run);
            assert_eq!(alive.1.unused, 0);
            file.write(&first_save, LIMIT).expect("write");
        }

        // Run 40: key 1 reaches EVICT_AFTER_UNUSED (40) and is evicted; key 2 survives.
        let Read::Stored(loaded) = file.read(LIMIT) else {
            panic!("run 40: expected stored");
        };
        let mut book = ShaderCacheBook::from_entries(loaded);
        assert!(book.get(2).is_some());
        let (final_save, evicted) = book.prepare_save();
        assert_eq!(evicted, 1);
        assert_eq!(final_save.len(), 1);
        assert_eq!(final_save[0].0, 2);
        assert_eq!(final_save[0].1.unused, 0);
    }

    #[test]
    fn shader_cache_over_size_cap_resets_file() {
        let folder = tempfile::tempdir().expect("temp folder");
        let file = ShaderCacheFile::new(folder.path());
        file.write(&sample_entries(), LIMIT).expect("write");
        assert!(
            matches!(file.read(8), Read::Dropped(why) if why == "over the size limit"),
            "lowered limit drops oversized file on read"
        );

        let oversized = vec![(
            1,
            ComposedEntry {
                wgsl: "a".repeat(2048),
                modules: vec![],
                unused: 0,
            },
        )];
        assert_eq!(file.write(&oversized, 1024).expect("over limit"), Written::OverLimit);
        assert!(matches!(file.read(LIMIT), Read::Missing), "old file deleted");
        assert_eq!(
            file.write(&oversized, 1024).expect("over limit again"),
            Written::OverLimit,
            "succeeds when no file exists to remove"
        );
    }
}
