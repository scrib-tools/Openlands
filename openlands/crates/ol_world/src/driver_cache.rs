//! The file of compiled pipelines the driver gave us (`docs/specs/pipeline-warmup.md` §5.7, W5): one per graphics
//! adapter, `<folder>/<adapter key>/pipeline-cache.bin`. Contents the driver made must come back whole and to the same
//! driver, and wgpu checks only their first bytes, so the file has a header of ours: the driver it is of, the length and a
//! hash of the contents. Anything that does not fit is dropped, and the next write replaces it.
//! `ol_world_bevy`'s `DriverCachePlugin` reads and writes it.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

const MAGIC: [u8; 8] = *b"OLDRVC\x00\x01";
/// Magic, driver, length, hash of the contents.
const HEADER: usize = 8 + 32 + 8 + 32;

/// The cache file of one adapter and driver.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriverCacheFile {
    path: PathBuf,
    driver: [u8; 32],
}

/// The contents of a file that fits.
#[derive(Debug)]
pub struct Stored {
    file: Vec<u8>,
}

impl Stored {
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.file[HEADER..]
    }

    /// The hash of the contents, as [`digest`] gives it.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        array(&self.file, 48)
    }
}

/// What reading gave.
#[derive(Debug)]
pub enum Read {
    /// No file yet.
    Missing,
    Stored(Stored),
    /// Not used, with the reason.
    Dropped(String),
}

/// What writing did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Written {
    Stored,
    /// Over the limit: nothing is stored and the old file is gone, so the next start begins a new one.
    OverLimit,
}

/// The hash the header keeps of the contents.
#[must_use]
pub fn digest(data: &[u8]) -> [u8; 32] {
    *blake3::hash(data).as_bytes()
}

fn array<const N: usize>(bytes: &[u8], at: usize) -> [u8; N] {
    let mut out = [0; N];
    out.copy_from_slice(&bytes[at..at + N]);
    out
}

impl DriverCacheFile {
    /// The file under `folder` for the adapter named `adapter` (a folder name), of `driver` (name and version, any text).
    #[must_use]
    pub fn new(folder: &Path, adapter: &str, driver: &str) -> Self {
        Self { path: folder.join(adapter).join("pipeline-cache.bin"), driver: digest(driver.as_bytes()) }
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Reads the file. Never an error: what cannot be used is [`Read::Dropped`].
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
            Ok(file) => self.check(file).map_or_else(|why| Read::Dropped(why.into()), Read::Stored),
            Err(e) => Read::Dropped(e.to_string()),
        }
    }

    fn check(&self, file: Vec<u8>) -> Result<Stored, &'static str> {
        if file.len() < HEADER || file[..8] != MAGIC {
            return Err("not a cache file of this version");
        }
        if array::<32>(&file, 8) != self.driver {
            return Err("made by another driver");
        }
        if u64::from_le_bytes(array(&file, 40)) != (file.len() - HEADER) as u64 {
            return Err("damaged: cut short");
        }
        let stored = Stored { file };
        if digest(stored.data()) == stored.digest() { Ok(stored) } else { Err("damaged: its hash differs") }
    }

    /// Writes `data` (whose [`digest`] is `hash`) to a temporary file and renames it into place.
    ///
    /// The temporary name is fixed, so an interrupted write leaves one file at most; two games writing at once can only
    /// make a file the hash refuses.
    pub fn write(&self, data: &[u8], hash: &[u8; 32], max_bytes: u64) -> io::Result<Written> {
        if data.len() as u64 > max_bytes {
            return match fs::remove_file(&self.path) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
                _ => Ok(Written::OverLimit),
            };
        }
        if let Some(folder) = self.path.parent() {
            fs::create_dir_all(folder)?;
        }
        let temp = self.path.with_extension("tmp");
        let stored = File::create(&temp).and_then(|mut file| {
            file.write_all(&MAGIC)?;
            file.write_all(&self.driver)?;
            file.write_all(&(data.len() as u64).to_le_bytes())?;
            file.write_all(hash)?;
            file.write_all(data)?;
            // Closed before the rename: Windows refuses to move an open file.
            file.sync_all()
        });
        stored.and_then(|()| fs::rename(&temp, &self.path)).inspect_err(|_| _ = fs::remove_file(&temp))?;
        Ok(Written::Stored)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMIT: u64 = 1024;

    fn file(folder: &tempfile::TempDir, driver: &str) -> DriverCacheFile {
        DriverCacheFile::new(folder.path(), "adapter_1_2", driver)
    }

    fn dropped(read: Read) -> String {
        match read {
            Read::Dropped(why) => why,
            other => panic!("expected it dropped, got {other:?}"),
        }
    }

    fn write(file: &DriverCacheFile, data: &[u8]) -> Written {
        file.write(data, &digest(data), LIMIT).expect("written")
    }

    #[test]
    fn driver_cache_round_trip() {
        let folder = tempfile::tempdir().expect("a folder");
        let file = file(&folder, "maker 1.0");
        assert!(matches!(file.read(LIMIT), Read::Missing));
        for data in [b"first".as_slice(), b"a second, longer one", b""] {
            assert_eq!(write(&file, data), Written::Stored);
            let Read::Stored(stored) = file.read(LIMIT) else { panic!("it was just written") };
            assert_eq!((stored.data(), stored.digest()), (data, digest(data)));
        }
        let names: Vec<_> = fs::read_dir(folder.path().join("adapter_1_2")).expect("its folder").flatten().map(|e| e.file_name()).collect();
        assert_eq!(names, ["pipeline-cache.bin"], "no temporary file stays");
    }

    #[test]
    fn driver_cache_damaged_file_is_dropped() {
        let folder = tempfile::tempdir().expect("a folder");
        let file = file(&folder, "maker 1.0");
        write(&file, b"compiled things");
        let whole = fs::read(file.path()).expect("readable");
        for (at, _) in whole.iter().enumerate() {
            let mut bad = whole.clone();
            bad[at] ^= 1;
            fs::write(file.path(), bad).expect("writable");
            dropped(file.read(LIMIT));
            fs::write(file.path(), &whole[..at]).expect("writable");
            dropped(file.read(LIMIT));
        }
        write(&file, b"compiled things");
        assert!(matches!(file.read(LIMIT), Read::Stored(_)), "the next write repairs it");
    }

    #[test]
    fn driver_cache_of_another_driver_is_dropped() {
        let folder = tempfile::tempdir().expect("a folder");
        write(&file(&folder, "maker 1.0"), b"old");
        let new = file(&folder, "maker 1.1");
        assert_eq!(dropped(new.read(LIMIT)), "made by another driver");
        write(&new, b"new");
        assert!(matches!(new.read(LIMIT), Read::Stored(_)), "it takes the old one's place");
    }

    #[test]
    fn driver_cache_over_the_limit_starts_again() {
        let folder = tempfile::tempdir().expect("a folder");
        let file = file(&folder, "maker 1.0");
        write(&file, b"small enough");
        assert_eq!(dropped(file.read(4)), "over the size limit", "a lowered limit counts for the file on disk");
        let large = vec![7; 1025];
        assert_eq!(write(&file, &large), Written::OverLimit);
        assert!(matches!(file.read(LIMIT), Read::Missing));
        assert_eq!(write(&file, &large), Written::OverLimit, "also with no file to remove");
    }
}
