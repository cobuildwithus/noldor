//! RFC 4648 Base64 codecs shared by the relay and verifier.

use anyhow::{Result, anyhow, bail};

pub fn encode(input: &[u8]) -> String {
    String::from_utf8(encode_bytes(input)).expect("base64 output is ASCII")
}

pub(crate) fn encode_bytes(input: &[u8]) -> Vec<u8> {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = Vec::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= input.len() {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
        out.push(TABLE[((n >> 18) & 0x3f) as usize]);
        out.push(TABLE[((n >> 12) & 0x3f) as usize]);
        out.push(TABLE[((n >> 6) & 0x3f) as usize]);
        out.push(TABLE[(n & 0x3f) as usize]);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = (input[i] as u32) << 16;
        out.push(TABLE[((n >> 18) & 0x3f) as usize]);
        out.push(TABLE[((n >> 12) & 0x3f) as usize]);
        out.push(b'=');
        out.push(b'=');
    } else if rem == 2 {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
        out.push(TABLE[((n >> 18) & 0x3f) as usize]);
        out.push(TABLE[((n >> 12) & 0x3f) as usize]);
        out.push(TABLE[((n >> 6) & 0x3f) as usize]);
        out.push(b'=');
    }
    out
}

pub(crate) fn decode_char(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Accept either alphabet and up to two trailing padding bytes. Callers decide
/// how to trim the surrounding whitespace. Internal whitespace stays invalid.
pub(crate) fn decode_flexible(input: &[u8]) -> Option<Vec<u8>> {
    let data = input
        .strip_suffix(b"==")
        .or_else(|| input.strip_suffix(b"="))
        .unwrap_or(input);
    if data.is_empty() || data.len() % 4 == 1 {
        return None;
    }
    let digit = |byte| match byte {
        b'-' => Some(62),
        b'_' => Some(63),
        _ => decode_char(byte),
    };
    let mut out = Vec::with_capacity(data.len() * 3 / 4);
    for chunk in data.chunks(4) {
        let a = digit(chunk[0])?;
        let b = digit(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk.len() >= 3 {
            let c = digit(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk.len() == 4 {
                out.push((c << 6) | digit(chunk[3])?);
            }
        }
    }
    Some(out)
}

pub fn decode(input: &str) -> Result<Vec<u8>> {
    let cleaned: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if cleaned.is_empty() {
        return Ok(Vec::new());
    }
    if cleaned.len() % 4 != 0 {
        bail!("invalid base64 length {}", cleaned.len());
    }

    let mut out = Vec::with_capacity((cleaned.len() / 4) * 3);
    let chunks = cleaned.chunks_exact(4);
    let total_chunks = chunks.len();
    for (idx, chunk) in chunks.enumerate() {
        let is_last = idx + 1 == total_chunks;
        let a = decode_char(chunk[0]).ok_or_else(|| anyhow!("invalid base64 byte {}", chunk[0]))?;
        let b = decode_char(chunk[1]).ok_or_else(|| anyhow!("invalid base64 byte {}", chunk[1]))?;

        if chunk[2] == b'=' {
            if !is_last || chunk[3] != b'=' {
                bail!("invalid base64 padding");
            }
            out.push((a << 2) | (b >> 4));
        } else if chunk[3] == b'=' {
            if !is_last {
                bail!("invalid base64 padding");
            }
            let c =
                decode_char(chunk[2]).ok_or_else(|| anyhow!("invalid base64 byte {}", chunk[2]))?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
        } else {
            let c =
                decode_char(chunk[2]).ok_or_else(|| anyhow!("invalid base64 byte {}", chunk[2]))?;
            let d =
                decode_char(chunk[3]).ok_or_else(|| anyhow!("invalid base64 byte {}", chunk[3]))?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
            out.push((c << 6) | d);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flexible_alphabets_and_padding_are_local_to_flexible_decoding() {
        for input in ["+/8=", "-_8", "+_8=="] {
            assert_eq!(decode_flexible(input.as_bytes()), Some(vec![251, 255]));
        }
        for input in ["", "==", "Y", "Y=Q", "Y Q", "YQ==="] {
            assert_eq!(decode_flexible(input.as_bytes()), None);
        }
        assert!(decode("-_8=").is_err());
        assert!(decode("YQ").is_err());
    }
}
