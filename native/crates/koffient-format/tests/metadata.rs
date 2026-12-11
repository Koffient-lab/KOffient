use koffient_format::{
    crc32, pack_gguf_with_metadata, FormatError, KoffIndex, MAX_METADATA_SIZE,
    SECTION_MODEL_METADATA,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::Cursor;

fn payload() -> Vec<u8> {
    let mut bytes = vec![0x5a; 100_000];
    bytes[..4].copy_from_slice(b"GGUF");
    bytes[4..8].copy_from_slice(&3u32.to_le_bytes());
    bytes[8..24].fill(0);
    bytes
}
fn metadata() -> Value {
    json!({
        "metadata_version": 1, "model_id": "fixture-q4", "model_name": "fixture",
        "source": format!("hf:org/fixture@{}", "1".repeat(40)), "model_revision": "1".repeat(40),
        "license": "apache-2.0", "license_sha256": "a".repeat(64), "quantization": "q4",
        "payload": {"format": "gguf", "bytes": payload().len(), "sha256": Sha256::digest(payload()).iter().map(|b|format!("{b:02x}")).collect::<String>()},
        "tokenizer": {"format": "gguf-embedded", "chat_template_key": "tokenizer.chat_template"},
        "runtime": {"engine": "llama.cpp", "engine_tag": "b12199", "n_ctx": 4096}
    })
}
fn pack(bytes: &[u8]) -> Result<Vec<u8>, FormatError> {
    let mut output = Cursor::new(Vec::new());
    pack_gguf_with_metadata(
        &mut Cursor::new(payload()),
        &mut output,
        "fixture",
        4096,
        Some(bytes),
    )?;
    Ok(output.into_inner())
}
fn valid() -> Vec<u8> {
    pack(&serde_json::to_vec(&metadata()).unwrap()).unwrap()
}
fn metadata_range(bytes: &[u8]) -> (usize, usize, usize) {
    let index = KoffIndex::read(&mut Cursor::new(bytes)).unwrap();
    let (n, section) = index
        .sections
        .iter()
        .enumerate()
        .find(|(_, s)| s.kind == SECTION_MODEL_METADATA)
        .unwrap();
    (
        section.offset as usize,
        section.length as usize,
        64 + n * 48,
    )
}
fn set_u64(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

#[test]
fn metadata_round_trip_is_optional_noncritical_and_payload_stays_at_eof() {
    let bytes = valid();
    let index = KoffIndex::read(&mut Cursor::new(&bytes)).unwrap();
    assert_eq!(index.header.minor, 3);
    assert_eq!(
        index
            .sections
            .iter()
            .find(|s| s.kind == SECTION_MODEL_METADATA)
            .unwrap()
            .flags,
        0
    );
    let meta = index.metadata.as_ref().unwrap();
    assert_eq!(meta.model_id, "fixture-q4");
    assert_eq!(meta.runtime.settings["n_ctx"], 4096);
    assert_eq!(
        index.payload().offset + index.payload().length,
        bytes.len() as u64
    );
    assert_eq!(&bytes[index.payload().offset as usize..], payload());
}

#[test]
fn invalid_json_utf8_depth_nodes_and_oversize_are_rejected() {
    for bytes in [
        b"{".to_vec(),
        vec![0xff],
        vec![b' '; MAX_METADATA_SIZE + 1],
        format!("{}0{}", "[".repeat(40), "]".repeat(40)).into_bytes(),
        format!("[{}0]", "0,".repeat(65_537)).into_bytes(),
    ] {
        assert!(pack(&bytes).is_err());
    }
}

#[test]
fn schema_identity_source_license_format_backend_size_and_hash_are_enforced() {
    for (pointer, value) in [
        ("/metadata_version", json!(2)),
        ("/model_name", json!("other")),
        ("/source", json!("unknown")),
        ("/source", json!("hf:org/model@main")),
        ("/model_revision", json!("2".repeat(40))),
        ("/license", json!("unknown")),
        ("/license_sha256", json!("unknown")),
        ("/payload/format", json!("onnx")),
        ("/runtime/engine", json!("onnxruntime")),
        ("/payload/bytes", json!(25)),
        ("/payload/sha256", json!("unknown")),
        ("/payload/sha256", json!("0".repeat(64))),
        ("/tokenizer/format", json!("external")),
    ] {
        let mut meta = metadata();
        *meta.pointer_mut(pointer).unwrap() = value;
        assert!(
            pack(&serde_json::to_vec(&meta).unwrap()).is_err(),
            "accepted {pointer}"
        );
    }
    let mut meta = metadata();
    meta["container_sha256"] = json!("0".repeat(64));
    assert!(pack(&serde_json::to_vec(&meta).unwrap()).is_err());
    let duplicate =
        serde_json::to_string(&metadata())
            .unwrap()
            .replacen('{', "{\"metadata_version\":1,", 1);
    assert!(pack(duplicate.as_bytes()).is_err());
}

#[test]
fn metadata_corruption_and_rechecksummed_invalid_json_are_rejected() {
    let mut bytes = valid();
    let (offset, length, entry) = metadata_range(&bytes);
    bytes[offset] = b'!';
    assert!(matches!(
        KoffIndex::read(&mut Cursor::new(&bytes)),
        Err(FormatError::Invalid("section checksum"))
    ));
    let crc = crc32(&bytes[offset..offset + length]);
    bytes[entry + 40..entry + 44].copy_from_slice(&crc.to_le_bytes());
    assert!(matches!(
        KoffIndex::read(&mut Cursor::new(&bytes)),
        Err(FormatError::Invalid("metadata JSON/schema"))
    ));
}

#[test]
fn payload_hash_detects_changed_weights_even_when_crc_is_repaired() {
    let mut bytes = valid();
    let index = KoffIndex::read(&mut Cursor::new(&bytes)).unwrap();
    let offset = index.payload().offset as usize;
    *bytes.last_mut().unwrap() ^= 1;
    let crc = crc32(&bytes[offset..]);
    bytes[64 + 48 + 40..64 + 48 + 44].copy_from_slice(&crc.to_le_bytes());
    assert!(matches!(
        KoffIndex::read(&mut Cursor::new(bytes)),
        Err(FormatError::Invalid("metadata payload SHA256 mismatch"))
    ));
}

#[test]
fn oversized_directory_metadata_is_rejected_before_body_allocation() {
    let mut bytes = valid();
    let (_, _, entry) = metadata_range(&bytes);
    let new_payload_offset = MAX_METADATA_SIZE + 8192;
    let new_size = new_payload_offset + payload().len();
    bytes.resize(new_size, 0);
    bytes[new_payload_offset..].copy_from_slice(&payload());
    set_u64(&mut bytes, 16, new_size as u64);
    set_u64(&mut bytes, 64 + 48 + 8, new_payload_offset as u64);
    set_u64(&mut bytes, entry + 16, MAX_METADATA_SIZE as u64 + 1);
    set_u64(&mut bytes, entry + 24, MAX_METADATA_SIZE as u64 + 1);
    assert!(matches!(
        KoffIndex::read(&mut Cursor::new(bytes)),
        Err(FormatError::Invalid("metadata size limit"))
    ));
}
