//! ImmersiveVR WebSocket & UDP LAN discovery wire protocol (matches
//! `crates/immersive-vr/src/server.rs` and `crates/immersive-vr/web/js/stream.js`).

use ivr_xr_core::StreamCodec;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub const DEFAULT_PORT: u16 = 13256;
pub const DISCOVER_PROBE: &[u8] = b"IVR_DISCOVER";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct LayoutRect {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct StreamLayout {
    pub width: usize,
    pub height: usize,
    pub left: LayoutRect,
    pub right: LayoutRect,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ServerSettingsEcho {
    pub divergence: f32,
    pub convergence: f32,
    pub resolution: usize,
    pub codec: StreamCodec,
    #[serde(default)]
    pub mute_pc: bool,
    #[serde(default)]
    pub fps: u32,
    #[serde(default)]
    pub bitrate: u32,
    #[serde(default)]
    pub hdr: bool,
    #[serde(default)]
    pub hdr_max_nits: f32,
    #[serde(default)]
    pub hdr_min_nits: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct StreamInfo {
    pub generation: u64,
    pub codec: StreamCodec,
    pub codec_string: String,
    pub fps: u32,
    pub bitrate_mbps: u32,
    pub layout: StreamLayout,
    pub resolutions: Vec<usize>,
    pub settings: ServerSettingsEcho,
    #[serde(default)]
    pub hdr: bool,
    #[serde(default)]
    pub source_hdr: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PongMessage {
    pub pong: f64,
    pub server_us: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DiscoveryReply {
    pub app: String,
    pub name: String,
    pub port: u16,
    pub tls: bool,
    #[serde(default)]
    pub version: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClientSettingsMsg {
    pub divergence: f32,
    pub convergence: f32,
    pub resolution: usize,
    pub codec: StreamCodec,
    pub mute_pc: bool,
    pub fps: u32,
    pub bitrate: u32,
    pub hdr: bool,
    pub hdr_max_nits: f32,
    pub hdr_min_nits: f32,
}

/// Decoded binary message from `/ws`.
#[derive(Debug, Clone)]
pub enum BinaryPacket {
    Video {
        keyframe: bool,
        timestamp_us: u64,
        divergence: f32,
        convergence: f32,
        payload: Vec<u8>,
    },
    Audio {
        timestamp_us: u64,
        pcm_s16le: Vec<i16>,
    },
}

pub fn parse_binary_packet(data: &[u8]) -> Option<BinaryPacket> {
    if data.is_empty() {
        return None;
    }
    match data[0] {
        1 => {
            if data.len() <= 18 {
                return None;
            }
            let keyframe = (data[1] & 1) != 0;
            let timestamp_us = u64::from_le_bytes(data[2..10].try_into().ok()?);
            let divergence = f32::from_le_bytes(data[10..14].try_into().ok()?);
            let convergence = f32::from_le_bytes(data[14..18].try_into().ok()?);
            Some(BinaryPacket::Video {
                keyframe,
                timestamp_us,
                divergence,
                convergence,
                payload: data[18..].to_vec(),
            })
        }
        2 => {
            if data.len() < 10 {
                return None;
            }
            let timestamp_us = u64::from_le_bytes(data[2..10].try_into().ok()?);
            let pcm_bytes = &data[10..];
            let mut pcm_s16le = Vec::with_capacity(pcm_bytes.len() / 2);
            for chunk in pcm_bytes.chunks_exact(2) {
                pcm_s16le.push(i16::from_le_bytes([chunk[0], chunk[1]]));
            }
            Some(BinaryPacket::Audio {
                timestamp_us,
                pcm_s16le,
            })
        }
        _ => None,
    }
}

/// Estimates PC-vs-headset clock offset from ping/pong round trips (same algorithm as `stream.js`).
#[derive(Default)]
pub struct ClockSync {
    samples: VecDeque<(f64, f64)>, // (rtt_ms, offset_ms)
    pub offset_ms: Option<f64>,
    pub rtt_ms: Option<f64>,
}

impl ClockSync {
    pub fn reset(&mut self) {
        self.samples.clear();
        self.offset_ms = None;
        self.rtt_ms = None;
    }

    pub fn record_pong(&mut self, sent_ms: f64, now_ms: f64, server_us: u64) {
        let rtt = (now_ms - sent_ms).max(0.0);
        let offset = (server_us as f64 / 1000.0) - (sent_ms + now_ms) * 0.5;
        self.samples.push_back((rtt, offset));
        while self.samples.len() > 20 {
            self.samples.pop_front();
        }
        if let Some(&(best_rtt, best_offset)) = self
            .samples
            .iter()
            .min_by(|a, b| a.0.total_cmp(&b.0))
        {
            self.rtt_ms = Some(best_rtt);
            self.offset_ms = Some(best_offset);
        }
    }

    /// Estimated milliseconds elapsed since the PC captured `timestamp_us`.
    pub fn latency_ms(&self, now_ms: f64, timestamp_us: u64) -> Option<f64> {
        self.offset_ms
            .map(|off| (now_ms + off - timestamp_us as f64 / 1000.0).max(0.0))
    }
}

pub fn unix_ms_f64() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_video_and_audio_packets() {
        let mut vid = vec![1u8, 1u8];
        vid.extend_from_slice(&123_456u64.to_le_bytes());
        vid.extend_from_slice(&2.5f32.to_le_bytes());
        vid.extend_from_slice(&0.5f32.to_le_bytes());
        vid.extend_from_slice(&[0x00, 0x00, 0x01, 0x26]);
        match parse_binary_packet(&vid) {
            Some(BinaryPacket::Video {
                keyframe,
                timestamp_us,
                divergence,
                convergence,
                payload,
            }) => {
                assert!(keyframe);
                assert_eq!(timestamp_us, 123_456);
                assert!((divergence - 2.5).abs() < 1e-6);
                assert!((convergence - 0.5).abs() < 1e-6);
                assert_eq!(payload, vec![0x00, 0x00, 0x01, 0x26]);
            }
            other => panic!("unexpected: {other:?}"),
        }

        let mut aud = vec![2u8, 0u8];
        aud.extend_from_slice(&999u64.to_le_bytes());
        aud.extend_from_slice(&(-1234i16).to_le_bytes());
        aud.extend_from_slice(&5678i16.to_le_bytes());
        match parse_binary_packet(&aud) {
            Some(BinaryPacket::Audio {
                timestamp_us,
                pcm_s16le,
            }) => {
                assert_eq!(timestamp_us, 999);
                assert_eq!(pcm_s16le, vec![-1234, 5678]);
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn clock_sync_picks_lowest_rtt() {
        let mut sync = ClockSync::default();
        sync.record_pong(1000.0, 1020.0, 2_010_000); // rtt 20, offset 1000
        sync.record_pong(2000.0, 2004.0, 3_002_000); // rtt 4, offset 1000
        assert!((sync.rtt_ms.unwrap() - 4.0).abs() < 1e-6);
        assert!((sync.offset_ms.unwrap() - 1000.0).abs() < 1e-6);
    }
}
