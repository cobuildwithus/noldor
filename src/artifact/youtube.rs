//! One supported source policy. Resolve a public video to its original Opus
//! audio stream, then fetch exactly the address issued by the same player.

use super::{Unavailable, https, link::Streams, public_url};
use crate::policy::parse_json_value_no_duplicate_keys;
use anyhow::{Result, ensure};
use serde_json::Value;
use zeroize::Zeroizing;

pub(super) const POLICY: &str = "youtube-opus-251-v1";
pub(super) const PLAYER: &str = "www.youtube.com";
const WATCH: &str = "https://www.youtube.com/watch?v=";
const MAX_METADATA: usize = 2 << 20;

pub(super) fn video(source: &str) -> Result<&str> {
    source
        .strip_prefix(WATCH)
        .filter(|id| {
            id.len() == 11
                && id
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
        })
        .ok_or_else(|| Unavailable.into())
}

pub(super) fn media_host(host: &str) -> bool {
    host.len() <= 253
        && host.strip_suffix(".googlevideo.com").is_some_and(|label| {
            (1..=63).contains(&label.len())
                && !label.starts_with('-')
                && !label.ends_with('-')
                && label
                    .bytes()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
        })
}

struct Track<'a> {
    host: &'a str,
    target: &'a str,
    size: usize,
    duration_ms: u64,
}

fn track<'a>(player: &'a Value, id: &str, limit: usize) -> Result<Track<'a>> {
    let details = &player["videoDetails"];
    ensure!(
        player["playabilityStatus"]["status"] == "OK"
            && details["videoId"] == id
            && details["isLiveContent"] != true
            && details["isLive"] != true
            && details["isPrivate"] != true,
        Unavailable
    );
    let formats = player["streamingData"]["adaptiveFormats"]
        .as_array()
        .ok_or(Unavailable)?;
    let mut choices = formats.iter().filter(|f| f["itag"] == 251);
    let selected = choices.next().ok_or(Unavailable)?;
    ensure!(
        choices.next().is_none()
            && selected["audioTrack"].is_null()
            && selected["isDrc"] != true
            && selected["drmFamilies"].is_null()
            && selected["signatureCipher"].is_null()
            && selected["cipher"].is_null()
            && selected["mimeType"] == "audio/webm; codecs=\"opus\"",
        Unavailable
    );
    let size = selected["contentLength"]
        .as_str()
        .and_then(|s| s.parse().ok())
        .ok_or(Unavailable)?;
    let duration_ms = selected["approxDurationMs"]
        .as_str()
        .and_then(|s| s.parse::<u64>().ok())
        .ok_or(Unavailable)?;
    let seconds = details["lengthSeconds"]
        .as_str()
        .and_then(|s| s.parse::<u64>().ok())
        .ok_or(Unavailable)?;
    ensure!(
        (1..=limit).contains(&size)
            && (1..=1_200_000).contains(&duration_ms)
            && duration_ms.abs_diff(seconds.saturating_mul(1000)) <= 2000,
        Unavailable
    );
    let (host, target) = public_url(selected["url"].as_str().ok_or(Unavailable)?)?;
    ensure!(
        media_host(host) && target.starts_with("/videoplayback?") && target.len() <= 16384,
        Unavailable
    );
    Ok(Track {
        host,
        target,
        size,
        duration_ms,
    })
}

// Only accept a standalone assignment at the start of a script on the
// verified watch page. Never execute scripts or search untrusted descriptions.
fn watch_player(page: &[u8]) -> Result<Value> {
    let html = std::str::from_utf8(page).map_err(|_| Unavailable)?;
    let mut players = html.split("<script").skip(1).filter_map(|block| {
        let (_, body) = block.split_once('>')?;
        let assignment = body
            .trim_start()
            .strip_prefix("var ytInitialPlayerResponse")?
            .trim_start()
            .strip_prefix('=')?
            .trim_start();
        let (literal, _) = assignment.split_once("</script>")?;
        let mut stream =
            serde_json::Deserializer::from_str(literal).into_iter::<serde::de::IgnoredAny>();
        stream.next()?.ok()?;
        let (raw, tail) = literal.split_at(stream.byte_offset());
        tail.trim_start().starts_with(';').then_some(raw)
    });
    let json = players.next().ok_or(Unavailable)?;
    ensure!(players.next().is_none(), Unavailable);
    parse_json_value_no_duplicate_keys(json.as_bytes()).map_err(|_| Unavailable.into())
}

pub(super) async fn fetch(
    streams: &mut Streams<'_>,
    source: &str,
    limit: usize,
) -> Result<(Zeroizing<Vec<u8>>, u64)> {
    let id = video(source)?;
    let (_, target) = public_url(source)?;
    let page = https::get(
        streams.open(PLAYER).await?,
        PLAYER,
        target,
        Some("text/html"),
        MAX_METADATA,
    )
    .await?;
    let player = watch_player(&page)?;
    drop(page);
    let selected = track(&player, id, limit)?;
    let media = https::get(
        streams.open(selected.host).await?,
        selected.host,
        selected.target,
        Some("audio/webm"),
        selected.size,
    )
    .await?;
    ensure!(
        media.len() == selected.size && media.starts_with(b"\x1aE\xdf\xa3"),
        Unavailable
    );
    Ok((media, selected.duration_ms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample() -> Value {
        json!({
            "playabilityStatus":{"status":"OK"},
            "videoDetails":{"videoId":"piano_W6-kn","lengthSeconds":"72"},
            "streamingData":{"adaptiveFormats":[{"itag":251,"contentLength":"1337",
                "approxDurationMs":"72012","mimeType":"audio/webm; codecs=\"opus\"",
                "url":"https://music.googlevideo.com/videoplayback?demo=1"}]}
        })
    }

    #[test]
    fn page_identifies_one_complete_stream() -> Result<()> {
        let page = format!(
            "<script nonce=\"demo\">var ytInitialPlayerResponse = {}; </script>",
            sample()
        );
        let parsed = watch_player(page.as_bytes())?;
        let id = video("https://www.youtube.com/watch?v=piano_W6-kn")?;
        let chosen = track(&parsed, id, 2000)?;
        assert_eq!(chosen.size, 1337);
        assert_eq!(chosen.duration_ms, 72012);
        assert_eq!(chosen.target, "/videoplayback?demo=1");
        assert!(watch_player(page.repeat(2).as_bytes()).is_err());
        assert!(track(&parsed, "different", 2000).is_err());
        assert!(track(&parsed, id, 500).is_err());
        assert!(video("https://www.youtube.com/watch?v=piano_W6-kn&next=1").is_err());
        Ok(())
    }

    #[test]
    fn no_guessing_about_public_access_or_audio_identity() {
        for (path, value) in [
            ("/playabilityStatus/status", json!("LOGIN_REQUIRED")),
            ("/videoDetails/lengthSeconds", json!("134")),
            (
                "/streamingData/adaptiveFormats/0/url",
                json!("https://wrong.example.net/videoplayback?demo=1"),
            ),
            ("/streamingData/adaptiveFormats/0/itag", json!(300)),
            ("/streamingData/adaptiveFormats/0/url", Value::Null),
        ] {
            let mut p = sample();
            *p.pointer_mut(path).unwrap() = value;
            assert!(track(&p, "piano_W6-kn", 2000).is_err());
        }
        let mut p = sample();
        p["streamingData"]["adaptiveFormats"][0]["audioTrack"] = json!({"id":"alternate"});
        assert!(track(&p, "piano_W6-kn", 2000).is_err());
        let mut p = sample();
        let tracks = p["streamingData"]["adaptiveFormats"]
            .as_array_mut()
            .unwrap();
        tracks.push(tracks[0].clone());
        assert!(track(&p, "piano_W6-kn", 2000).is_err());
    }
}
