//! Bounded-memory container reader. Never allocate from the payload length.
use super::*;
use sha2::{Digest, Sha256};
use std::io::{Read, Seek, SeekFrom, Write};

pub const STREAM_BUFFER_SIZE: usize = 64 * 1024;
const MAX_MANIFEST_SIZE: u64 = 20 + 4096;
const MAX_LAYOUT_ENTRIES: u32 = 1_000_000;

const fn crc_table() -> [u32; 256] {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}
const CRC_TABLE: [u32; 256] = crc_table();

pub(crate) struct Crc32(u32);
impl Crc32 {
    pub(crate) fn new() -> Self {
        Self(!0)
    }
    pub(crate) fn update(&mut self, data: &[u8]) {
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("crc") {
            // SAFETY: feature detection precedes this call. The implementation uses bounded slices,
            // not unaligned pointer loads. CRC32 IEEE (not CRC32C) has the same state as the fallback.
            self.0 = unsafe { crc_update_arm(self.0, data) };
            return;
        }
        self.0 = crc_update_software(self.0, data);
    }
    pub(crate) fn finish(self) -> u32 {
        !self.0
    }
}

fn crc_update_software(mut crc: u32, data: &[u8]) -> u32 {
    for &byte in data {
        crc = CRC_TABLE[((crc ^ u32::from(byte)) & 0xff) as usize] ^ (crc >> 8);
    }
    crc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc_update_arm(mut crc: u32, data: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32b, __crc32d};
    let mut words = data.chunks_exact(8);
    for word in &mut words {
        crc = __crc32d(crc, u64::from_le_bytes(word.try_into().unwrap()));
    }
    for &byte in words.remainder() {
        crc = __crc32b(crc, byte);
    }
    crc
}

#[cfg(test)]
mod crc_tests {
    use super::*;

    // Independent, bit-by-bit IEEE reference. Do not derive expected values from our table or packer.
    fn reference(data: &[u8]) -> u32 {
        let mut crc = !0u32;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xedb8_8320 & (0u32.wrapping_sub(crc & 1)));
            }
        }
        !crc
    }

    #[test]
    fn crc_matches_independent_reference_at_word_and_stream_boundaries() {
        let data: Vec<u8> = (0..STREAM_BUFFER_SIZE + 32)
            .map(|i| ((i * 197 + i / 7) & 255) as u8)
            .collect();
        for offset in 0..8 {
            for length in [
                0, 1, 7, 8, 9, 15, 16, 17, 255, 256, 257, 65535, 65536, 65537,
            ] {
                let bytes = &data[offset..offset + length];
                let expected = reference(bytes);
                assert_eq!(!crc_update_software(!0, bytes), expected);
                let mut crc = Crc32::new();
                crc.update(bytes);
                assert_eq!(crc.finish(), expected, "offset={offset}, length={length}");
            }
        }
    }

    #[test]
    fn crc_chunk_boundaries_do_not_change_integrity() {
        let data: Vec<u8> = (0..STREAM_BUFFER_SIZE + 37)
            .map(|i| (i * 31) as u8)
            .collect();
        let expected = reference(&data);
        for chunk_size in [1, 3, 7, 8, 9, 127, 4096, STREAM_BUFFER_SIZE] {
            let mut crc = Crc32::new();
            for part in data.chunks(chunk_size) {
                crc.update(part);
            }
            assert_eq!(crc.finish(), expected, "chunk size={chunk_size}");
        }
    }
}

/// A validated directory, not an owning copy of the model. Keep the same open,
/// immutable file alive through backend loading; offsets do not authorize a new path read.
#[derive(Debug)]
pub struct KoffIndex {
    pub header: Header,
    pub sections: Vec<Section>,
    pub manifest: Manifest,
    pub layout_entries: Option<u32>,
    pub metadata: Option<ModelMetadata>,
}

impl KoffIndex {
    pub fn read_file(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        Self::read(&mut fs::File::open(path)?)
    }

    pub fn read<R: Read + Seek>(reader: &mut R) -> Result<Self, FormatError> {
        Self::read_with_progress(reader, |_, _| true)
    }

    /// Validate structure, every section CRC, and bounded metadata. `progress`
    /// receives scanned section bytes / total section bytes (padding excluded).
    /// Returning false cancels between at most 64 KiB reads. This is a linear
    /// integrity check, not model semantic validation or cryptographic authentication.
    pub fn read_with_progress<R: Read + Seek, F: FnMut(u64, u64) -> bool>(
        reader: &mut R,
        mut progress: F,
    ) -> Result<Self, FormatError> {
        let file_size = reader.seek(SeekFrom::End(0))?;
        if file_size < HEADER_SIZE as u64 {
            return Err(FormatError::Invalid("header magic/size"));
        }
        reader.seek(SeekFrom::Start(0))?;
        let mut raw = [0u8; HEADER_SIZE];
        reader.read_exact(&mut raw)?;
        if &raw[..4] != MAGIC {
            return Err(FormatError::Invalid("header magic/size"));
        }
        let major = u16_at(&raw, 4)?;
        let minor = u16_at(&raw, 6)?;
        if major != 0 || !(1..=3).contains(&minor) {
            return Err(FormatError::UnsupportedVersion(major, minor));
        }
        if u32_at(&raw, 8)? != 0 {
            return Err(FormatError::Invalid("unknown header flags"));
        }
        if u32_at(&raw, 12)? != HEADER_SIZE as u32 {
            return Err(FormatError::Invalid("header size"));
        }
        if u64_at(&raw, 16)? != file_size {
            return Err(FormatError::Invalid("file size mismatch"));
        }
        if raw[40..].iter().any(|&b| b != 0) {
            return Err(FormatError::Invalid("reserved header bytes"));
        }
        let directory_offset = u64_at(&raw, 24)?;
        let directory_length = u64_at(&raw, 32)?;
        if directory_offset < HEADER_SIZE as u64
            || directory_length == 0
            || directory_length % DIRECTORY_ENTRY_SIZE as u64 != 0
        {
            return Err(FormatError::Invalid("directory layout"));
        }
        let count = directory_length / DIRECTORY_ENTRY_SIZE as u64;
        if count > MAX_SECTIONS as u64 {
            return Err(FormatError::Invalid("too many sections"));
        }
        let dir_end = checked_end(directory_offset, directory_length, file_size)?;
        let mut sections = Vec::with_capacity(count as usize);
        let mut ranges = vec![(0, HEADER_SIZE as u64), (directory_offset, dir_end)];
        let mut seen = std::collections::BTreeSet::new();
        reader.seek(SeekFrom::Start(directory_offset))?;
        for _ in 0..count {
            let mut entry = [0u8; DIRECTORY_ENTRY_SIZE];
            reader.read_exact(&mut entry)?;
            let section = Section {
                kind: u32_at(&entry, 0)?,
                flags: u32_at(&entry, 4)?,
                offset: u64_at(&entry, 8)?,
                length: u64_at(&entry, 16)?,
                logical_length: u64_at(&entry, 24)?,
                alignment: u32_at(&entry, 32)?,
                id: u32_at(&entry, 36)?,
                crc32: u32_at(&entry, 40)?,
            };
            if u32_at(&entry, 44)? != 0 {
                return Err(FormatError::Invalid("section reserved bytes"));
            }
            if section.flags & !CRITICAL != 0 {
                return Err(FormatError::Invalid("unknown section flags"));
            }
            if !section.alignment.is_power_of_two() || section.alignment > 1_048_576 {
                return Err(FormatError::Invalid("section alignment"));
            }
            if !section.offset.is_multiple_of(u64::from(section.alignment))
                || section.length == 0
                || section.logical_length != section.length
            {
                return Err(FormatError::Invalid("section alignment/length"));
            }
            if ![
                SECTION_MANIFEST,
                SECTION_MODEL_PAYLOAD,
                SECTION_EXTERNAL_WEIGHTS,
                SECTION_LAYOUT_PLAN,
                SECTION_MODEL_METADATA,
            ]
            .contains(&section.kind)
                && section.flags & CRITICAL != 0
            {
                return Err(FormatError::Invalid("unknown required section"));
            }
            if !seen.insert((section.kind, section.id)) {
                return Err(FormatError::Invalid("duplicate section kind/id"));
            }
            ranges.push((
                section.offset,
                checked_end(section.offset, section.length, file_size)?,
            ));
            sections.push(section);
        }
        ranges.sort_unstable();
        if ranges.windows(2).any(|p| p[0].1 > p[1].0) {
            return Err(FormatError::Invalid("overlapping sections"));
        }
        let manifests: Vec<_> = sections
            .iter()
            .filter(|s| s.kind == SECTION_MANIFEST)
            .collect();
        if manifests.len() != 1 {
            return Err(FormatError::Invalid("exactly one manifest required"));
        }
        let meta = manifests[0];
        if meta.length > MAX_MANIFEST_SIZE {
            return Err(FormatError::Invalid("manifest size limit"));
        }
        let mut bytes = vec![0u8; meta.length as usize];
        reader.seek(SeekFrom::Start(meta.offset))?;
        reader.read_exact(&mut bytes)?;
        let manifest = Manifest::decode(&bytes)?;
        let payloads: Vec<_> = sections
            .iter()
            .filter(|s| s.kind == SECTION_MODEL_PAYLOAD && s.id == manifest.payload_id)
            .collect();
        if payloads.len() != 1 {
            return Err(FormatError::Invalid("missing model payload"));
        }
        let payload = payloads[0];
        let external: Vec<_> = sections
            .iter()
            .filter(|s| s.kind == SECTION_EXTERNAL_WEIGHTS)
            .collect();
        let layouts: Vec<_> = sections
            .iter()
            .filter(|s| s.kind == SECTION_LAYOUT_PLAN)
            .collect();
        if external.len() > 1 || layouts.len() > 1 || external.len() != layouts.len() {
            return Err(FormatError::Invalid(
                "external weights require exactly one layout plan",
            ));
        }
        match (manifest.format()?, manifest.backend()?) {
            (ModelFormat::Onnx, Backend::OnnxRuntime) => {
                if minor == 1 && !external.is_empty() {
                    return Err(FormatError::Invalid("external weights require KOFF 0.2"));
                }
            }
            (ModelFormat::Gguf, Backend::LlamaCpp) => {
                if minor < 3 {
                    return Err(FormatError::Invalid("GGUF requires KOFF 0.3"));
                }
                if !external.is_empty()
                    || sections
                        .iter()
                        .filter(|s| s.kind == SECTION_MODEL_PAYLOAD)
                        .count()
                        != 1
                {
                    return Err(FormatError::Invalid(
                        "GGUF must be one self-contained payload",
                    ));
                }
                // Backend receives a FILE* positioned here: EOF must be the payload boundary,
                // so malformed GGUF offsets cannot address another container section.
                if payload.alignment < 32 || payload.offset + payload.length != file_size {
                    return Err(FormatError::Invalid(
                        "GGUF must be aligned and end at file EOF",
                    ));
                }
                reader.seek(SeekFrom::Start(payload.offset))?;
                check_gguf_header(reader, payload.length)?;
            }
            _ => return Err(FormatError::Invalid("model format/backend mismatch")),
        }
        let metadata_sections: Vec<_> = sections
            .iter()
            .filter(|s| s.kind == SECTION_MODEL_METADATA)
            .collect();
        if metadata_sections.len() > 1 {
            return Err(FormatError::Invalid("at most one model metadata section"));
        }
        let mut metadata_bytes = Vec::new();
        let mut payload_sha = None;
        if let Some(section) = metadata_sections.first() {
            if minor != 3 || manifest.format()? != ModelFormat::Gguf || section.flags != 0 {
                return Err(FormatError::Invalid(
                    "metadata requires optional GGUF KOFF 0.3 section",
                ));
            }
            if section.length > MAX_METADATA_SIZE as u64 {
                return Err(FormatError::Invalid("metadata size limit"));
            }
            metadata_bytes.reserve_exact(section.length as usize);
            payload_sha = Some(Sha256::new());
        }
        let total: u64 = sections.iter().map(|s| s.length).sum(); // disjoint ranges fit file_size
        if !progress(0, total) {
            return Err(FormatError::Cancelled);
        }
        let mut done = 0;
        let mut buffer = vec![0u8; STREAM_BUFFER_SIZE];
        for section in &sections {
            reader.seek(SeekFrom::Start(section.offset))?;
            let mut remaining = section.length;
            let mut crc = Crc32::new();
            while remaining != 0 {
                let n = remaining.min(STREAM_BUFFER_SIZE as u64) as usize;
                reader.read_exact(&mut buffer[..n])?;
                crc.update(&buffer[..n]);
                if section.kind == SECTION_MODEL_METADATA {
                    metadata_bytes.extend_from_slice(&buffer[..n]);
                }
                if section.kind == SECTION_MODEL_PAYLOAD && section.id == manifest.payload_id {
                    if let Some(sha) = payload_sha.as_mut() {
                        sha.update(&buffer[..n]);
                    }
                }
                remaining -= n as u64;
                done += n as u64;
                if !progress(done, total) {
                    return Err(FormatError::Cancelled);
                }
            }
            if crc.finish() != section.crc32 {
                return Err(FormatError::Invalid("section checksum"));
            }
        }
        let metadata = if let Some(sha) = payload_sha {
            let metadata = ModelMetadata::parse(&metadata_bytes, &manifest, payload.length)?;
            let actual: [u8; 32] = sha.finalize().into();
            if actual != metadata.payload_digest()? {
                return Err(FormatError::Invalid("metadata payload SHA256 mismatch"));
            }
            Some(metadata)
        } else {
            None
        };
        let layout_entries =
            if let (Some(weights), Some(layout)) = (external.first(), layouts.first()) {
                Some(validate_layout(reader, layout, weights.length)?)
            } else {
                None
            };
        if reader.seek(SeekFrom::End(0))? != file_size {
            return Err(FormatError::Invalid("file changed during validation"));
        }
        Ok(Self {
            header: Header {
                major,
                minor,
                flags: 0,
                file_size,
                directory_offset,
                directory_length,
            },
            sections,
            manifest,
            layout_entries,
            metadata,
        })
    }

    pub fn payload(&self) -> &Section {
        self.sections
            .iter()
            .find(|s| s.kind == SECTION_MODEL_PAYLOAD && s.id == self.manifest.payload_id)
            .expect("validated index has its manifest payload")
    }
}

fn checked_end(offset: u64, length: u64, file_length: u64) -> Result<u64, FormatError> {
    let end = offset.checked_add(length).ok_or(FormatError::Overflow)?;
    if end > file_length {
        return Err(FormatError::Invalid("section outside file"));
    }
    Ok(end)
}

fn check_gguf_header(reader: &mut impl Read, length: u64) -> Result<(), FormatError> {
    if length < 24 {
        return Err(FormatError::Invalid("GGUF header size"));
    }
    let mut header = [0u8; 24];
    reader.read_exact(&mut header)?;
    if &header[..4] != b"GGUF" || ![2, 3].contains(&u32_at(&header, 4)?) {
        return Err(FormatError::Invalid(
            "GGUF magic/version (little-endian v2/v3 required)",
        ));
    }
    Ok(())
}

fn validate_layout<R: Read + Seek>(
    reader: &mut R,
    section: &Section,
    weights: u64,
) -> Result<u32, FormatError> {
    if section.length < 16 {
        return Err(FormatError::Invalid("layout header"));
    }
    reader.seek(SeekFrom::Start(section.offset))?;
    let mut header = [0u8; 16];
    reader.read_exact(&mut header)?;
    if &header[..4] != LAYOUT_MAGIC || u32_at(&header, 12)? != 0 {
        return Err(FormatError::Invalid("layout header"));
    }
    let alignment = u32_at(&header, 4)?;
    let count = u32_at(&header, 8)?;
    if !(16..=1_048_576).contains(&alignment)
        || !alignment.is_power_of_two()
        || count == 0
        || count > MAX_LAYOUT_ENTRIES
    {
        return Err(FormatError::Invalid("layout alignment/count"));
    }
    if section.length != 16 + u64::from(count) * LAYOUT_ENTRY_SIZE as u64 {
        return Err(FormatError::Invalid("layout byte length"));
    }
    // At most 24 MB for the existing v0.2 maximum of one million tensors;
    // no weights or entire layout byte buffer is retained.
    let mut entries = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let mut entry = [0u8; LAYOUT_ENTRY_SIZE];
        reader.read_exact(&mut entry)?;
        let id = u32_at(&entry, 0)?;
        let offset = u64_at(&entry, 8)?;
        let length = u64_at(&entry, 16)?;
        if length == 0 || offset % u64::from(alignment) != 0 {
            return Err(FormatError::Invalid("invalid tensor placement"));
        }
        entries.push((id, offset, checked_end(offset, length, weights)?));
    }
    entries.sort_unstable_by_key(|e| e.0);
    if entries.windows(2).any(|p| p[0].0 == p[1].0) {
        return Err(FormatError::Invalid("duplicate tensor id"));
    }
    entries.sort_unstable_by_key(|e| e.1);
    if entries.windows(2).any(|p| p[0].2 > p[1].1) {
        return Err(FormatError::Invalid("overlapping weight ranges"));
    }
    Ok(count)
}

/// Package an unmodified GGUF in KOFF 0.3 using a 64 KiB copy buffer. Both
/// streams must be seekable; output must be empty and distinct from input.
/// Writes the valid header last; failures leave an invalid artifact, never a
/// misleading success. The caller owns exclusive creation, sync and publication.
pub fn pack_gguf<R: Read + Seek, W: Write + Seek>(
    input: &mut R,
    output: &mut W,
    name: &str,
    alignment: u32,
) -> Result<KoffIndex, FormatError> {
    pack_gguf_with_metadata(input, output, name, alignment, None)
}

/// Same wire format and ownership contract as `pack_gguf`, with optional bounded
/// input metadata. The expected payload SHA256 is checked during the copy pass.
pub fn pack_gguf_with_metadata<R: Read + Seek, W: Write + Seek>(
    input: &mut R,
    output: &mut W,
    name: &str,
    alignment: u32,
    metadata_json: Option<&[u8]>,
) -> Result<KoffIndex, FormatError> {
    if !(32..=1_048_576).contains(&alignment) || !alignment.is_power_of_two() {
        return Err(FormatError::Invalid(
            "GGUF alignment must be a power of two >=32",
        ));
    }
    let payload_length = input.seek(SeekFrom::End(0))?;
    input.seek(SeekFrom::Start(0))?;
    check_gguf_header(input, payload_length)?;
    let manifest = Manifest::gguf(name, 1);
    let manifest_bytes = manifest.encode()?;
    let metadata = metadata_json
        .map(|bytes| ModelMetadata::parse(bytes, &manifest, payload_length))
        .transpose()?;
    if output.seek(SeekFrom::End(0))? != 0 {
        return Err(FormatError::Invalid("output must be empty"));
    }
    let section_count = if metadata.is_some() { 3 } else { 2 };
    let manifest_offset = (HEADER_SIZE + section_count * DIRECTORY_ENTRY_SIZE) as u64;
    let metadata_offset = align_up(manifest_offset as usize + manifest_bytes.len(), 16)?;
    let prefix_end = metadata_json
        .map_or(manifest_offset as usize + manifest_bytes.len(), |bytes| {
            metadata_offset + bytes.len()
        });
    let payload_offset = align_up(prefix_end, alignment as usize)? as u64;
    let file_size = payload_offset
        .checked_add(payload_length)
        .ok_or(FormatError::Overflow)?;
    // Explicit zero padding avoids depending on sparse-file behavior of a Write+Seek adapter.
    let mut buffer = vec![0u8; STREAM_BUFFER_SIZE];
    let mut padding = payload_offset;
    while padding != 0 {
        let n = padding.min(STREAM_BUFFER_SIZE as u64) as usize;
        output.write_all(&buffer[..n])?;
        padding -= n as u64;
    }
    input.seek(SeekFrom::Start(0))?;
    let mut remaining = payload_length;
    let mut crc = Crc32::new();
    let mut sha = metadata.as_ref().map(|_| Sha256::new());
    while remaining != 0 {
        let n = remaining.min(STREAM_BUFFER_SIZE as u64) as usize;
        input.read_exact(&mut buffer[..n])?;
        output.write_all(&buffer[..n])?;
        crc.update(&buffer[..n]);
        if let Some(sha) = sha.as_mut() {
            sha.update(&buffer[..n]);
        }
        remaining -= n as u64;
    }
    if input.seek(SeekFrom::End(0))? != payload_length {
        return Err(FormatError::Invalid("input changed while packaging"));
    }
    if let (Some(sha), Some(meta)) = (sha, metadata.as_ref()) {
        let actual: [u8; 32] = sha.finalize().into();
        if actual != meta.payload_digest()? {
            return Err(FormatError::Invalid("metadata payload SHA256 mismatch"));
        }
    }
    let mut sections = vec![
        Section {
            kind: SECTION_MANIFEST,
            flags: CRITICAL,
            offset: manifest_offset,
            length: manifest_bytes.len() as u64,
            logical_length: manifest_bytes.len() as u64,
            alignment: 16,
            id: 0,
            crc32: crc32(&manifest_bytes),
        },
        Section {
            kind: SECTION_MODEL_PAYLOAD,
            flags: CRITICAL,
            offset: payload_offset,
            length: payload_length,
            logical_length: payload_length,
            alignment,
            id: 1,
            crc32: crc.finish(),
        },
    ];
    output.seek(SeekFrom::Start(manifest_offset))?;
    output.write_all(&manifest_bytes)?;
    if let Some(bytes) = metadata_json {
        sections.push(Section {
            kind: SECTION_MODEL_METADATA,
            flags: 0,
            offset: metadata_offset as u64,
            length: bytes.len() as u64,
            logical_length: bytes.len() as u64,
            alignment: 16,
            id: 0,
            crc32: crc32(bytes),
        });
        output.seek(SeekFrom::Start(metadata_offset as u64))?;
        output.write_all(bytes)?;
    }
    output.seek(SeekFrom::Start(HEADER_SIZE as u64))?;
    for section in &sections {
        let mut entry = [0u8; DIRECTORY_ENTRY_SIZE];
        entry[..4].copy_from_slice(&section.kind.to_le_bytes());
        entry[4..8].copy_from_slice(&section.flags.to_le_bytes());
        entry[8..16].copy_from_slice(&section.offset.to_le_bytes());
        entry[16..24].copy_from_slice(&section.length.to_le_bytes());
        entry[24..32].copy_from_slice(&section.logical_length.to_le_bytes());
        entry[32..36].copy_from_slice(&section.alignment.to_le_bytes());
        entry[36..40].copy_from_slice(&section.id.to_le_bytes());
        entry[40..44].copy_from_slice(&section.crc32.to_le_bytes());
        output.write_all(&entry)?;
    }
    let header = Header {
        major: 0,
        minor: 3,
        flags: 0,
        file_size,
        directory_offset: HEADER_SIZE as u64,
        directory_length: (section_count * DIRECTORY_ENTRY_SIZE) as u64,
    };
    let mut raw = [0u8; HEADER_SIZE];
    raw[..4].copy_from_slice(MAGIC);
    raw[6..8].copy_from_slice(&3u16.to_le_bytes());
    raw[12..16].copy_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
    raw[16..24].copy_from_slice(&file_size.to_le_bytes());
    raw[24..32].copy_from_slice(&header.directory_offset.to_le_bytes());
    raw[32..40].copy_from_slice(&header.directory_length.to_le_bytes());
    output.seek(SeekFrom::Start(0))?;
    output.write_all(&raw)?;
    output.flush()?;
    Ok(KoffIndex {
        header,
        sections,
        manifest,
        layout_entries: None,
        metadata,
    })
}
