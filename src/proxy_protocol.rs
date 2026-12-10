//! Address accounting and bounded HAProxy PROXY protocol v2 decoding.

use std::{
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    str::FromStr,
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use tokio::io::{AsyncRead, AsyncReadExt};

pub fn canonicalize_ip(ip: IpAddr) -> IpAddr {
    ip.to_canonical()
}

pub fn per_ip_bucket_key(ip: IpAddr) -> IpAddr {
    match canonicalize_ip(ip) {
        IpAddr::V6(v6) if !v6.is_loopback() => {
            IpAddr::V6(Ipv6Addr::from(u128::from(v6) & (u128::MAX << 64)))
        }
        ip => ip,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IpCidr {
    network: IpAddr,
    prefix: u8,
}

impl FromStr for IpCidr {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        let (network, prefix) = value
            .split_once('/')
            .context("expected an IP address with a CIDR prefix")?;
        let ip: IpAddr = network.parse()?;
        let prefix: u8 = prefix.parse()?;
        ensure!(
            prefix <= if ip.is_ipv4() { 32 } else { 128 },
            "invalid CIDR prefix"
        );
        Ok(Self {
            network: ip,
            prefix,
        })
    }
}

impl IpCidr {
    pub fn matches(&self, ip: IpAddr) -> bool {
        match (self.network, canonicalize_ip(ip)) {
            (IpAddr::V4(net), IpAddr::V4(ip)) => {
                (u32::from(net) ^ u32::from(ip)).leading_zeros() >= u32::from(self.prefix)
            }
            (IpAddr::V6(net), IpAddr::V6(ip)) => {
                (u128::from(net) ^ u128::from(ip)).leading_zeros() >= u32::from(self.prefix)
            }
            (IpAddr::V6(net), IpAddr::V4(ip))
                if net.to_ipv4_mapped().is_some() && self.prefix >= 96 =>
            {
                (u128::from(net) ^ u128::from(ip.to_ipv6_mapped())).leading_zeros()
                    >= u32::from(self.prefix)
            }
            _ => false,
        }
    }
}

const SIGNATURE: &[u8; 12] = b"\r\n\r\n\0\r\nQUIT\n";
const MAX_PAYLOAD: usize = 520;

pub async fn parse_proxy_v2_header<S: AsyncRead + Unpin>(
    stream: &mut S,
    timeout_dur: Duration,
) -> Result<Option<SocketAddr>> {
    tokio::time::timeout(timeout_dur.min(Duration::from_secs(2)), async {
        let mut header = [0; 16];
        stream.read_exact(&mut header).await?;
        ensure!(&header[..12] == SIGNATURE, "invalid PROXY v2 signature");
        ensure!(
            matches!(header[12], 0x20 | 0x21),
            "invalid PROXY v2 version or command"
        );
        let len = usize::from(u16::from_be_bytes([header[14], header[15]]));
        ensure!(len <= MAX_PAYLOAD, "PROXY v2 payload too large");
        let mut buf = [0; MAX_PAYLOAD];
        let payload = &mut buf[..len];
        stream.read_exact(payload).await?;
        if header[12] == 0x20 {
            return Ok(None);
        }
        let (ip, port_offset, address_len) = match header[13] {
            0x11 if len >= 12 => (
                IpAddr::V4(Ipv4Addr::from(<[u8; 4]>::try_from(&payload[..4])?)),
                8,
                12,
            ),
            0x21 if len >= 36 => (
                IpAddr::V6(Ipv6Addr::from(<[u8; 16]>::try_from(&payload[..16])?)),
                32,
                36,
            ),
            _ => bail!("unsupported or truncated PROXY v2 TCP address"),
        };
        let port = u16::from_be_bytes([payload[port_offset], payload[port_offset + 1]]);
        let mut tlvs = &payload[address_len..];
        while !tlvs.is_empty() {
            ensure!(tlvs.len() >= 3, "truncated PROXY v2 TLV header");
            let len = usize::from(u16::from_be_bytes([tlvs[1], tlvs[2]]));
            tlvs = tlvs
                .get(3 + len..)
                .context("truncated PROXY v2 TLV value")?;
        }
        Ok(Some(SocketAddr::new(canonicalize_ip(ip), port)))
    })
    .await
    .context("PROXY v2 header timed out")?
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncWriteExt;

    fn header(command: u8, family: u8, payload: &[u8]) -> Vec<u8> {
        let mut wire = SIGNATURE.to_vec();
        wire.extend([command, family]);
        wire.extend((payload.len() as u16).to_be_bytes());
        wire.extend(payload);
        wire
    }

    #[test]
    fn fleet_address_accounting_and_cidrs() {
        let ip = |s: &str| s.parse::<IpAddr>().unwrap();
        for (net, inside, outside) in [
            ("172.31.0.0/16", "::ffff:172.31.8.4", "172.32.0.1"),
            ("fd00::/8", "fd7f::3", "fcff::3"),
            ("0.0.0.0/0", "255.255.255.255", "::1"),
            ("::/0", "ff00::1", "192.0.2.1"),
            ("::ffff:192.0.2.0/120", "192.0.2.255", "192.0.3.1"),
            ("192.0.2.3/32", "192.0.2.3", "192.0.2.2"),
            ("::1/128", "::1", "::2"),
        ] {
            let cidr: IpCidr = net.parse().unwrap();
            assert!(cidr.matches(ip(inside)));
            assert!(!cidr.matches(ip(outside)));
        }
        for invalid in ["::1/129", "127.0.0.1/33", "127.0.0.1", "10/8", "::/-1"] {
            assert!(invalid.parse::<IpCidr>().is_err());
        }
        for (source, bucket) in [
            ("::ffff:127.0.0.2", "127.0.0.2"),
            ("192.0.2.1", "192.0.2.1"),
            ("::1", "::1"),
            ("2001:db8:2:a:3::ffff", "2001:db8:2:a::"),
        ] {
            assert_eq!(per_ip_bucket_key(ip(source)), ip(bucket));
        }
    }

    #[tokio::test]
    async fn fleet_proxy_v2_reads_exactly_one_header() -> Result<()> {
        let mut ipv4 = vec![192, 0, 2, 33, 10, 0, 0, 2, 1, 2, 0, 80];
        ipv4.extend([0xea, 0, 2, 0x12, 0x34]);
        let mut ipv6 = vec![0; 36];
        ipv6[..16].copy_from_slice(&"2001:db8::c".parse::<Ipv6Addr>()?.octets());
        ipv6[32..34].copy_from_slice(&443u16.to_be_bytes());
        for (wire, expected) in [
            (header(0x21, 0x11, &ipv4), Some("192.0.2.33:258".parse()?)),
            (
                header(0x21, 0x21, &ipv6),
                Some("[2001:db8::c]:443".parse()?),
            ),
            (header(0x20, 0xff, &[0; 520]), None),
        ] {
            let (mut writer, mut stream) = tokio::io::duplex(64);
            let send = async {
                for byte in wire {
                    writer.write_all(&[byte]).await?;
                }
                writer.write_all(b"hello").await?;
                Ok::<(), anyhow::Error>(())
            };
            let recv = async {
                assert_eq!(
                    parse_proxy_v2_header(&mut stream, Duration::from_secs(2)).await?,
                    expected
                );
                let mut next = [0; 5];
                stream.read_exact(&mut next).await?;
                assert_eq!(&next, b"hello");
                Ok(())
            };
            tokio::try_join!(send, recv)?;
        }
        Ok(())
    }

    #[tokio::test]
    async fn fleet_proxy_v2_rejects_malformed_or_stalled_headers() {
        let mut bad_signature = header(0x21, 0x11, &[0; 12]);
        bad_signature[0] = 0;
        let mut bad_tlv = vec![0; 12];
        bad_tlv.extend([1, 0, 10, 4]);
        let mut truncated = header(0x21, 0x21, &[0; 36]);
        truncated.pop();
        for wire in [
            bad_signature,
            truncated,
            header(0x10, 0, &[]),
            header(0x22, 0, &[]),
            header(0x21, 0x12, &[0; 12]),
            header(0x21, 0x21, &[0; 35]),
            header(0x21, 0x11, &[0; 11]),
            header(0x21, 0x11, &bad_tlv),
            header(0x21, 0x11, &[0; 13]),
            header(0x20, 0, &[0; 521]),
        ] {
            assert!(
                parse_proxy_v2_header(&mut wire.as_slice(), Duration::from_secs(1))
                    .await
                    .is_err()
            );
        }
        let (_slow, mut stream) = tokio::io::duplex(64);
        assert!(
            parse_proxy_v2_header(&mut stream, Duration::from_millis(10))
                .await
                .unwrap_err()
                .to_string()
                .contains("timed out")
        );
    }
}
