use koffient_format::{
    crc32, pack_gguf, pack_onnx, Backend, FormatError, KoffFile, KoffIndex, ModelFormat,
    DIRECTORY_ENTRY_SIZE, HEADER_SIZE, STREAM_BUFFER_SIZE,
};
use std::io::{self, Cursor, Read, Seek, SeekFrom};

// Header fixture for container tests, not an executable language model.
fn gguf(size: usize) -> Vec<u8> {
    let mut bytes = vec![0x5a; size.max(24)];
    bytes[..4].copy_from_slice(b"GGUF");
    bytes[4..8].copy_from_slice(&3u32.to_le_bytes());
    bytes[8..24].fill(0);
    bytes
}

fn package(size: usize) -> Vec<u8> {
    let mut out = Cursor::new(Vec::new());
    pack_gguf(&mut Cursor::new(gguf(size)), &mut out, "test-gguf", 4096).unwrap();
    out.into_inner()
}

fn u64_field(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

fn patch_manifest(bytes: &mut [u8], at: usize, value: u16) {
    let offset = u64_field(bytes, HEADER_SIZE + 8) as usize;
    let length = u64_field(bytes, HEADER_SIZE + 16) as usize;
    bytes[offset + at..offset + at + 2].copy_from_slice(&value.to_le_bytes());
    let crc = crc32(&bytes[offset..offset + length]);
    bytes[HEADER_SIZE + 40..HEADER_SIZE + 44].copy_from_slice(&crc.to_le_bytes());
}

#[test]
fn gguf_roundtrip_preserves_every_payload_byte_and_uses_explicit_types() {
    let bytes = package(200_000);
    let index = KoffIndex::read(&mut Cursor::new(&bytes)).unwrap();
    assert_eq!(index.header.minor, 3);
    assert_eq!(index.manifest.format().unwrap(), ModelFormat::Gguf);
    assert_eq!(index.manifest.backend().unwrap(), Backend::LlamaCpp);
    assert_eq!(index.payload().offset, 4096);
    assert_eq!(index.payload().length, 200_000);
    assert_eq!(
        index.payload().offset + index.payload().length,
        bytes.len() as u64
    );
    assert_eq!(&bytes[4096..], gguf(200_000));
    assert_eq!(KoffFile::parse(bytes).unwrap().payload(), gguf(200_000));
}

#[test]
fn onnx_v01_remains_supported_with_original_wire_values() {
    let bytes = pack_onnx("old-model", b"opaque ONNX payload", 64).unwrap();
    let index = KoffIndex::read(&mut Cursor::new(&bytes)).unwrap();
    assert_eq!(index.header.minor, 1);
    assert_eq!(index.manifest.model_format, 1);
    assert_eq!(index.manifest.backend_hint, 1);
    assert_eq!(
        KoffFile::parse(bytes).unwrap().payload(),
        b"opaque ONNX payload"
    );
}

#[test]
fn unknown_formats_backends_and_mismatched_pairs_are_rejected_after_valid_crc() {
    for (field, value) in [(4, 99), (6, 99), (6, Backend::OnnxRuntime as u16)] {
        let mut bytes = package(100);
        patch_manifest(&mut bytes, field, value);
        assert!(KoffIndex::read(&mut Cursor::new(bytes)).is_err());
    }
}

#[test]
fn gguf_cannot_be_smuggled_into_older_container_versions() {
    for version in [1u16, 2] {
        let mut bytes = package(100);
        bytes[6..8].copy_from_slice(&version.to_le_bytes());
        assert!(KoffIndex::read(&mut Cursor::new(bytes)).is_err());
    }
}

#[test]
fn future_container_version_is_not_guessed() {
    let mut bytes = package(100);
    bytes[6..8].copy_from_slice(&4u16.to_le_bytes());
    assert!(matches!(
        KoffIndex::read(&mut Cursor::new(bytes)),
        Err(FormatError::UnsupportedVersion(0, 4))
    ));
}

#[test]
fn corruption_is_detected_in_the_last_payload_chunk() {
    let mut bytes = package(300_000);
    *bytes.last_mut().unwrap() ^= 1;
    assert!(matches!(
        KoffIndex::read(&mut Cursor::new(bytes)),
        Err(FormatError::Invalid("section checksum"))
    ));
}

#[test]
fn truncated_file_and_overflowing_section_are_rejected() {
    let mut truncated = package(100);
    truncated.pop();
    assert!(KoffIndex::read(&mut Cursor::new(truncated)).is_err());
    let mut overflow = package(100);
    let entry = HEADER_SIZE + DIRECTORY_ENTRY_SIZE;
    overflow[entry + 8..entry + 16].copy_from_slice(&(u64::MAX - 31).to_le_bytes());
    overflow[entry + 32..entry + 36].copy_from_slice(&32u32.to_le_bytes());
    assert!(matches!(
        KoffIndex::read(&mut Cursor::new(overflow)),
        Err(FormatError::Overflow)
    ));
}

#[test]
fn section_count_is_checked_before_directory_allocation() {
    let mut bytes = package(100);
    bytes[32..40].copy_from_slice(&(u64::MAX / 48 * 48).to_le_bytes());
    assert!(matches!(
        KoffIndex::read(&mut Cursor::new(bytes)),
        Err(FormatError::Invalid("too many sections"))
    ));
}

#[test]
fn sections_cannot_overlap_or_repeat_the_same_kind_and_id() {
    let entry = HEADER_SIZE + DIRECTORY_ENTRY_SIZE;
    let mut overlap = package(100);
    overlap[entry + 8..entry + 16].copy_from_slice(&160u64.to_le_bytes());
    overlap[entry + 32..entry + 36].copy_from_slice(&32u32.to_le_bytes());
    assert!(matches!(
        KoffIndex::read(&mut Cursor::new(overlap)),
        Err(FormatError::Invalid("overlapping sections"))
    ));
    let mut duplicate = package(100);
    duplicate[entry..entry + 4].copy_from_slice(&1u32.to_le_bytes());
    duplicate[entry + 36..entry + 40].copy_from_slice(&0u32.to_le_bytes());
    assert!(matches!(
        KoffIndex::read(&mut Cursor::new(duplicate)),
        Err(FormatError::Invalid("duplicate section kind/id"))
    ));
}

#[test]
fn unknown_critical_sections_and_flags_fail_closed() {
    let entry = HEADER_SIZE + DIRECTORY_ENTRY_SIZE;
    let mut bytes = package(100);
    bytes[entry..entry + 4].copy_from_slice(&99u32.to_le_bytes());
    assert!(matches!(
        KoffIndex::read(&mut Cursor::new(bytes)),
        Err(FormatError::Invalid("unknown required section"))
    ));
    let mut flags = package(100);
    flags[8..12].copy_from_slice(&1u32.to_le_bytes());
    assert!(KoffIndex::read(&mut Cursor::new(flags)).is_err());
}

#[test]
fn gguf_payload_must_end_at_physical_eof() {
    let mut bytes = package(100);
    bytes.push(0);
    let length = bytes.len() as u64;
    bytes[16..24].copy_from_slice(&length.to_le_bytes());
    assert!(matches!(
        KoffIndex::read(&mut Cursor::new(bytes)),
        Err(FormatError::Invalid(
            "GGUF must be aligned and end at file EOF"
        ))
    ));
}

#[test]
fn invalid_gguf_header_never_produces_a_valid_container() {
    for mut bytes in [vec![0u8; 100], gguf(24)] {
        if bytes.starts_with(b"GGUF") {
            bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
        }
        let mut output = Cursor::new(Vec::new());
        assert!(pack_gguf(&mut Cursor::new(bytes), &mut output, "invalid", 4096).is_err());
        assert!(output.into_inner().is_empty());
    }
}

#[test]
fn packing_rejects_bad_alignment_and_existing_output() {
    for align in [0, 16, 31, 33, 2_097_152] {
        assert!(pack_gguf(
            &mut Cursor::new(gguf(24)),
            &mut Cursor::new(Vec::new()),
            "a",
            align
        )
        .is_err());
    }
    let mut out = Cursor::new(b"preserve me".to_vec());
    assert!(pack_gguf(&mut Cursor::new(gguf(24)), &mut out, "a", 32).is_err());
    assert_eq!(out.into_inner(), b"preserve me");
}

struct BoundedReads {
    inner: Cursor<Vec<u8>>,
    bytes_read: usize,
}
impl Read for BoundedReads {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        assert!(
            buf.len() <= STREAM_BUFFER_SIZE,
            "payload-sized read/allocation"
        );
        let n = self.inner.read(buf)?;
        self.bytes_read += n;
        Ok(n)
    }
}
impl Seek for BoundedReads {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        self.inner.seek(to)
    }
}

#[test]
fn validation_reads_large_payload_in_bounded_chunks_and_reports_progress() {
    let mut reader = BoundedReads {
        inner: Cursor::new(package(2_000_000)),
        bytes_read: 0,
    };
    let mut previous = 0;
    let index = KoffIndex::read_with_progress(&mut reader, |done, total| {
        assert!(done >= previous && done <= total);
        previous = done;
        true
    })
    .unwrap();
    assert_eq!(
        previous,
        index.sections.iter().map(|s| s.length).sum::<u64>()
    );
    assert!(reader.bytes_read < 2_001_000);
}

#[test]
fn cancellation_stops_reading_before_the_remaining_payload() {
    let mut reader = BoundedReads {
        inner: Cursor::new(package(2_000_000)),
        bytes_read: 0,
    };
    assert!(matches!(
        KoffIndex::read_with_progress(&mut reader, |done, _| done < 100_000),
        Err(FormatError::Cancelled)
    ));
    assert!(reader.bytes_read < 200_000);
}

#[test]
fn oversized_manifest_is_rejected_before_it_is_read() {
    let mut out = Cursor::new(Vec::new());
    pack_gguf(&mut Cursor::new(gguf(100)), &mut out, "x", 1_048_576).unwrap();
    let mut bytes = out.into_inner();
    bytes[HEADER_SIZE + 16..HEADER_SIZE + 24].copy_from_slice(&500_000u64.to_le_bytes());
    bytes[HEADER_SIZE + 24..HEADER_SIZE + 32].copy_from_slice(&500_000u64.to_le_bytes());
    let mut reader = BoundedReads {
        inner: Cursor::new(bytes),
        bytes_read: 0,
    };
    assert!(matches!(
        KoffIndex::read(&mut reader),
        Err(FormatError::Invalid("manifest size limit"))
    ));
    assert!(reader.bytes_read < 1024);
}
