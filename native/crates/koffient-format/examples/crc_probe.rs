//! Link with native/tests/crc_probe_main.c for an on-device check of the actual format library.
//! This static example is not part of the production Core/JNI ABI.
use koffient_format::crc32;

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

#[unsafe(no_mangle)]
pub extern "C" fn koffient_crc_selftest() -> i32 {
    if crc32(b"123456789") != 0xcbf4_3926 || crc32(b"") != 0 {
        return -1;
    }
    let data: Vec<u8> = (0..65568)
        .map(|i| ((i * 197 + i / 7) & 255) as u8)
        .collect();
    for offset in 0..8 {
        for length in [
            0, 1, 7, 8, 9, 15, 16, 17, 255, 256, 257, 65535, 65536, 65537,
        ] {
            let bytes = &data[offset..offset + length];
            if crc32(bytes) != reference(bytes) {
                return -2;
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("crc") {
        return 2;
    }
    1
}
