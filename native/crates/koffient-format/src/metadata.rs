use super::{Backend, FormatError, Manifest, ModelFormat};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub const MAX_METADATA_SIZE: usize = 4 * 1024 * 1024;

/// Input provenance only. Container hash belongs in the external provenance record,
/// otherwise it would depend on its own bytes. Neither CRC nor SHA is a signature.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelMetadata {
    pub metadata_version: u32,
    pub model_id: String,
    pub model_name: String,
    pub source: String,
    pub model_revision: String,
    pub license: String,
    pub license_sha256: String,
    pub quantization: String,
    pub payload: PayloadMetadata,
    pub tokenizer: TokenizerMetadata,
    pub runtime: RuntimeMetadata,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PayloadMetadata {
    pub format: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TokenizerMetadata {
    pub format: String,
    pub chat_template_key: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RuntimeMetadata {
    pub engine: String,
    pub engine_tag: String,
    #[serde(flatten)]
    pub settings: Map<String, Value>,
}

fn known_text(value: &str) -> bool {
    !value.trim().is_empty()
        && !["unknown", "none", "n/a"].contains(&value.trim().to_ascii_lowercase().as_str())
        && !value.contains('\0')
}

fn hash_bytes(value: &str) -> Result<[u8; 32], FormatError> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(FormatError::Invalid(
            "metadata SHA256 must be 64 lowercase hex characters",
        ));
    }
    let mut result = [0; 32];
    for (n, byte) in result.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[2 * n..2 * n + 2], 16)
            .map_err(|_| FormatError::Invalid("metadata SHA256"))?;
    }
    Ok(result)
}

fn bounded_json(bytes: &[u8]) -> Result<(), FormatError> {
    if bytes.is_empty() || bytes.len() > MAX_METADATA_SIZE {
        return Err(FormatError::Invalid("metadata size limit"));
    }
    // Bound node/depth expansion before serde allocates a JSON tree. Strings count
    // toward the byte cap; punctuation inside escaped strings is not structural.
    let (mut quoted, mut escaped, mut depth, mut nodes) = (false, false, 0u32, 0u32);
    for &byte in bytes {
        if quoted {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                quoted = false;
            }
        } else {
            match byte {
                b'"' => quoted = true,
                b'{' | b'[' => {
                    depth += 1;
                    nodes += 1;
                }
                b'}' | b']' => depth = depth.saturating_sub(1),
                b',' | b':' => nodes += 1,
                _ => {}
            }
            if depth > 32 || nodes > 65_536 {
                return Err(FormatError::Invalid("metadata JSON complexity limit"));
            }
        }
    }
    Ok(())
}

impl ModelMetadata {
    pub fn parse(
        bytes: &[u8],
        manifest: &Manifest,
        payload_bytes: u64,
    ) -> Result<Self, FormatError> {
        bounded_json(bytes)?;
        let value: Self = serde_json::from_slice(bytes)
            .map_err(|_| FormatError::Invalid("metadata JSON/schema"))?;
        if value.metadata_version != 1
            || !known_text(&value.model_id)
            || value.model_name != manifest.model_name
            || !known_text(&value.quantization)
        {
            return Err(FormatError::Invalid("metadata model identity/version"));
        }
        let (repository, revision) = value
            .source
            .strip_prefix("hf:")
            .and_then(|s| s.split_once('@'))
            .ok_or(FormatError::Invalid("metadata pinned source required"))?;
        let (owner, repository_name) = repository
            .split_once('/')
            .ok_or(FormatError::Invalid("metadata pinned source required"))?;
        if [owner, repository_name].iter().any(|s| {
            s.is_empty()
                || !s
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
        }) || revision.len() != 40
            || !revision
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            || value.model_revision != revision
        {
            return Err(FormatError::Invalid("metadata pinned source required"));
        }
        if !known_text(&value.license) {
            return Err(FormatError::Invalid("metadata license required"));
        }
        hash_bytes(&value.license_sha256)?;
        hash_bytes(&value.payload.sha256)?;
        if manifest.format()? != ModelFormat::Gguf
            || manifest.backend()? != Backend::LlamaCpp
            || value.payload.format != "gguf"
            || value.payload.bytes != payload_bytes
            || value.runtime.engine != "llama.cpp"
            || !known_text(&value.runtime.engine_tag)
            || value.tokenizer.format != "gguf-embedded"
            || value.tokenizer.chat_template_key != "tokenizer.chat_template"
        {
            return Err(FormatError::Invalid(
                "metadata payload/backend/tokenizer mismatch",
            ));
        }
        Ok(value)
    }

    pub(crate) fn payload_digest(&self) -> Result<[u8; 32], FormatError> {
        hash_bytes(&self.payload.sha256)
    }

    pub fn to_json(&self) -> Result<String, FormatError> {
        serde_json::to_string(self).map_err(|_| FormatError::Invalid("metadata JSON encoding"))
    }
}
