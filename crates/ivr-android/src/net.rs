//! Async WebSocket streaming client + UDP LAN auto-discovery for the standalone
//! OpenXR APK client.

use crate::protocol::{
    parse_binary_packet, unix_ms_f64, BinaryPacket, ClientSettingsMsg, ClockSync, DiscoveryReply,
    PongMessage, StreamInfo, DEFAULT_PORT, DISCOVER_PROBE,
};
use futures_util::{SinkExt, StreamExt};
use ivr_xr_core::{DiscoveredServer, XrSettings};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{DigitallySignedStruct, SignatureScheme};
use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, watch};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::Connector;

/// Encoded video packet delivered from the network thread to the hardware decoder.
#[derive(Debug, Clone)]
pub struct VideoChunk {
    pub generation: u64,
    pub keyframe: bool,
    pub timestamp_us: u64,
    pub payload: Vec<u8>,
}

/// Snapshot of network state read by the XR render thread.
#[derive(Debug, Clone, Default)]
pub struct NetSnapshot {
    pub connected: bool,
    pub connected_url: Option<String>,
    pub problem: Option<String>,
    pub stream_info: Option<StreamInfo>,
    pub recv_fps: f32,
    pub mbps: f32,
    pub recv_latency_ms: Option<f64>,
    pub rtt_ms: Option<f64>,
    pub discovered: Vec<DiscoveredServer>,
}

pub enum NetCommand {
    Connect(String),
    SendSettings(ClientSettingsMsg),
    RequestKeyframe,
}

pub struct NetClient {
    cmd_tx: mpsc::UnboundedSender<NetCommand>,
    pub snapshot: Arc<Mutex<NetSnapshot>>,
    pub video_rx: Mutex<mpsc::Receiver<VideoChunk>>,
    pub stream_info_rx: watch::Receiver<Option<StreamInfo>>,
    /// Set by the network task whenever a video packet had to be dropped because
    /// the decoder queue was full, telling the decoder to skip straight to the next IDR.
    pub dropped_video: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    _thread: Option<std::thread::JoinHandle<()>>,
}

impl NetClient {
    pub fn start(
        initial_url: Option<String>,
        initial_settings: &XrSettings,
        audio_cb: Arc<dyn Fn(&[i16]) + Send + Sync>,
    ) -> Self {
        let _ = rustls::crypto::ring::default_provider().install_default();

        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        // Bounded video queue: if decoder stalls, network drops deltas and asks for keyframe.
        let (video_tx, video_rx) = mpsc::channel(24);
        let (info_tx, info_rx) = watch::channel(None);
        let dropped_video = Arc::new(AtomicBool::new(false));
        let snapshot = Arc::new(Mutex::new(NetSnapshot {
            problem: Some("未连接：请在「服务器连接」选择 PC / Not connected".into()),
            ..Default::default()
        }));
        let stop = Arc::new(AtomicBool::new(false));

        let init_settings_msg = ClientSettingsMsg {
            divergence: initial_settings.divergence,
            convergence: initial_settings.convergence,
            resolution: initial_settings.resolution,
            codec: initial_settings.codec,
            mute_pc: initial_settings.mute_pc,
            fps: initial_settings.effective_fps(None),
            bitrate: initial_settings.bitrate_mbps,
            hdr: initial_settings.hdr,
            hdr_max_nits: initial_settings.hdr_max_nits,
            hdr_min_nits: initial_settings.hdr_min_nits,
        };

        let snap_bg = snapshot.clone();
        let stop_bg = stop.clone();
        let dropped_bg = dropped_video.clone();
        let thread = std::thread::Builder::new()
            .name("ivr-net".into())
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(e) => {
                        tracing::error!(%e, "failed to create tokio runtime");
                        return;
                    }
                };
                rt.block_on(async move {
                    let disc_snap = snap_bg.clone();
                    let disc_stop = stop_bg.clone();
                    tokio::spawn(run_discovery_loop(disc_snap, disc_stop));

                    run_ws_manager(
                        initial_url,
                        init_settings_msg,
                        cmd_rx,
                        video_tx,
                        info_tx,
                        snap_bg,
                        dropped_bg,
                        stop_bg,
                        audio_cb,
                    )
                    .await;
                });
            })
            .expect("spawn network thread");

        Self {
            cmd_tx,
            snapshot,
            video_rx: Mutex::new(video_rx),
            stream_info_rx: info_rx,
            dropped_video,
            stop,
            _thread: Some(thread),
        }
    }

    pub fn connect(&self, url: String) {
        let _ = self.cmd_tx.send(NetCommand::Connect(url));
    }

    pub fn send_settings(&self, settings: &XrSettings, effective_fps: u32) {
        let _ = self.cmd_tx.send(NetCommand::SendSettings(ClientSettingsMsg {
            divergence: settings.divergence,
            convergence: settings.convergence,
            resolution: settings.resolution,
            codec: settings.codec,
            mute_pc: settings.mute_pc,
            fps: effective_fps,
            bitrate: settings.bitrate_mbps,
            hdr: settings.hdr,
            hdr_max_nits: settings.hdr_max_nits,
            hdr_min_nits: settings.hdr_min_nits,
        }));
    }

    pub fn request_keyframe(&self) {
        let _ = self.cmd_tx.send(NetCommand::RequestKeyframe);
    }

    pub fn poll_snapshot(&self) -> NetSnapshot {
        self.snapshot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

impl Drop for NetClient {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
    }
}

/// Custom TLS verifier that accepts ImmersiveVR's self-signed LAN certificate.
#[derive(Debug)]
struct AcceptLanSelfSigned;

impl ServerCertVerifier for AcceptLanSelfSigned {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> std::result::Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![
            SignatureScheme::RSA_PKCS1_SHA256,
            SignatureScheme::RSA_PKCS1_SHA384,
            SignatureScheme::RSA_PKCS1_SHA512,
            SignatureScheme::ECDSA_NISTP256_SHA256,
            SignatureScheme::ECDSA_NISTP384_SHA384,
            SignatureScheme::ECDSA_NISTP521_SHA512,
            SignatureScheme::RSA_PSS_SHA256,
            SignatureScheme::RSA_PSS_SHA384,
            SignatureScheme::RSA_PSS_SHA512,
            SignatureScheme::ED25519,
        ]
    }
}

fn tls_connector() -> Connector {
    let cfg = rustls::ClientConfig::builder()
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(AcceptLanSelfSigned))
        .with_no_client_auth();
    Connector::Rustls(Arc::new(cfg))
}

async fn run_discovery_loop(snapshot: Arc<Mutex<NetSnapshot>>, stop: Arc<AtomicBool>) {
    let socket = match tokio::net::UdpSocket::bind(SocketAddr::from(([0, 0, 0, 0], 0))).await {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!(%e, "UDP discovery client bind failed");
            return;
        }
    };
    let _ = socket.set_broadcast(true);
    let broadcast_target = SocketAddr::new(IpAddr::V4(Ipv4Addr::BROADCAST), DEFAULT_PORT);
    let mut seen: BTreeMap<String, (DiscoveredServer, Instant)> = BTreeMap::new();
    let mut buf = [0u8; 512];
    let mut tick = tokio::time::interval(Duration::from_secs(3));

    while !stop.load(Ordering::Acquire) {
        tokio::select! {
            _ = tick.tick() => {
                let _ = socket.send_to(DISCOVER_PROBE, broadcast_target).await;
                // Expire servers unseen for >15 s
                seen.retain(|_, (_, at)| at.elapsed() < Duration::from_secs(15));
                let list: Vec<DiscoveredServer> = seen.values().map(|(s, _)| s.clone()).collect();
                snapshot.lock().unwrap_or_else(|e| e.into_inner()).discovered = list;
            }
            res = socket.recv_from(&mut buf) => {
                if let Ok((n, peer)) = res {
                    if let Ok(reply) = serde_json::from_slice::<DiscoveryReply>(&buf[..n]) {
                        if reply.app == "immersive-vr" {
                            let scheme = if reply.tls { "wss" } else { "ws" };
                            let url = format!("{scheme}://{}:{}/ws", peer.ip(), reply.port);
                            let srv = DiscoveredServer {
                                name: reply.name,
                                url: url.clone(),
                                is_local: peer.ip().is_loopback(),
                            };
                            seen.insert(url, (srv, Instant::now()));
                            let list: Vec<DiscoveredServer> = seen.values().map(|(s, _)| s.clone()).collect();
                            snapshot.lock().unwrap_or_else(|e| e.into_inner()).discovered = list;
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_ws_manager(
    mut current_url: Option<String>,
    mut current_settings: ClientSettingsMsg,
    mut cmd_rx: mpsc::UnboundedReceiver<NetCommand>,
    video_tx: mpsc::Sender<VideoChunk>,
    info_tx: watch::Sender<Option<StreamInfo>>,
    snapshot: Arc<Mutex<NetSnapshot>>,
    dropped_video: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    audio_cb: Arc<dyn Fn(&[i16]) + Send + Sync>,
) {
    while !stop.load(Ordering::Acquire) {
        // Wait for a server URL if none set yet (or auto-pick first discovered server!).
        while current_url.as_ref().is_none_or(|u| u.is_empty()) {
            if stop.load(Ordering::Acquire) {
                return;
            }
            // Auto-connect if LAN discovery found a server
            let auto = snapshot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .discovered
                .first()
                .map(|s| s.url.clone());
            if let Some(url) = auto {
                current_url = Some(url);
                break;
            }
            tokio::select! {
                cmd = cmd_rx.recv() => match cmd {
                    Some(NetCommand::Connect(url)) => current_url = Some(url),
                    Some(NetCommand::SendSettings(s)) => current_settings = s,
                    Some(NetCommand::RequestKeyframe) => {}
                    None => return,
                },
                _ = tokio::time::sleep(Duration::from_millis(250)) => {}
            }
        }

        let url = current_url.clone().unwrap();
        {
            let mut s = snapshot.lock().unwrap_or_else(|e| e.into_inner());
            s.connected = false;
            s.connected_url = Some(url.clone());
            s.problem = Some(format!("正在连接 {url}… / Connecting…"));
        }

        let connect_fut = tokio_tungstenite::connect_async_tls_with_config(
            &url,
            None,
            true,
            Some(tls_connector()),
        );
        let ws_res = tokio::time::timeout(Duration::from_secs(6), connect_fut).await;
        let ws_stream = match ws_res {
            Ok(Ok((ws, _))) => ws,
            Ok(Err(err)) => {
                tracing::warn!(%url, %err, "WebSocket connect failed");
                snapshot.lock().unwrap_or_else(|e| e.into_inner()).problem =
                    Some(format!("连接失败 ({url}): {err}"));
                // Wait 2s or until user picks another server
                tokio::select! {
                    cmd = cmd_rx.recv() => match cmd {
                        Some(NetCommand::Connect(new_url)) => current_url = Some(new_url),
                        Some(NetCommand::SendSettings(s)) => current_settings = s,
                        Some(NetCommand::RequestKeyframe) => {}
                        None => return,
                    },
                    _ = tokio::time::sleep(Duration::from_secs(2)) => {}
                }
                continue;
            }
            Err(_) => {
                snapshot.lock().unwrap_or_else(|e| e.into_inner()).problem =
                    Some(format!("连接超时 ({url}) / Connection timed out"));
                tokio::select! {
                    cmd = cmd_rx.recv() => match cmd {
                        Some(NetCommand::Connect(new_url)) => current_url = Some(new_url),
                        Some(NetCommand::SendSettings(s)) => current_settings = s,
                        Some(NetCommand::RequestKeyframe) => {}
                        None => return,
                    },
                    _ = tokio::time::sleep(Duration::from_secs(2)) => {}
                }
                continue;
            }
        };

        tracing::info!(%url, "connected to ImmersiveVR server");
        {
            let mut s = snapshot.lock().unwrap_or_else(|e| e.into_inner());
            s.connected = true;
            s.connected_url = Some(url.clone());
            s.problem = None;
        }

        let (mut write, mut read) = ws_stream.split();
        // Send initial settings and initial ping burst
        if let Ok(json) = serde_json::to_string(&current_settings) {
            let _ = write.send(Message::Text(json.into())).await;
        }
        let ping_msg = serde_json::json!({ "ping": unix_ms_f64() }).to_string();
        let _ = write.send(Message::Text(ping_msg.into())).await;

        let mut clock = ClockSync::default();
        let mut generation: u64 = 0;
        let mut recv_frames: u32 = 0;
        let mut recv_bytes: usize = 0;
        let mut stats_since = Instant::now();
        let mut last_kf_req: Option<Instant> = None;
        let mut ping_tick = tokio::time::interval(Duration::from_secs(2));
        let mut switch_url: Option<String> = None;

        while !stop.load(Ordering::Acquire) {
            tokio::select! {
                _ = ping_tick.tick() => {
                    let msg = serde_json::json!({ "ping": unix_ms_f64() }).to_string();
                    if write.send(Message::Text(msg.into())).await.is_err() {
                        break;
                    }
                }
                cmd = cmd_rx.recv() => match cmd {
                    Some(NetCommand::Connect(new_url)) => {
                        switch_url = Some(new_url);
                        break;
                    }
                    Some(NetCommand::SendSettings(s)) => {
                        current_settings = s;
                        if let Ok(json) = serde_json::to_string(&current_settings) {
                            if write.send(Message::Text(json.into())).await.is_err() {
                                break;
                            }
                        }
                    }
                    Some(NetCommand::RequestKeyframe) => {
                        if write.send(Message::Text(r#"{"keyframe":true}"#.into())).await.is_err() {
                            break;
                        }
                    }
                    None => return,
                },
                msg = read.next() => match msg {
                    Some(Ok(Message::Text(text))) => {
                        if let Ok(pong) = serde_json::from_str::<PongMessage>(&text) {
                            clock.record_pong(pong.pong, unix_ms_f64(), pong.server_us);
                            let mut s = snapshot.lock().unwrap_or_else(|e| e.into_inner());
                            s.rtt_ms = clock.rtt_ms;
                        } else if let Ok(info) = serde_json::from_str::<StreamInfo>(&text) {
                            generation = info.generation;
                            let _ = info_tx.send(Some(info.clone()));
                            let mut s = snapshot.lock().unwrap_or_else(|e| e.into_inner());
                            s.stream_info = Some(info);
                            s.problem = None;
                        }
                    }
                    Some(Ok(Message::Binary(bytes))) => {
                        recv_bytes += bytes.len();
                        match parse_binary_packet(&bytes) {
                            Some(BinaryPacket::Video { keyframe, timestamp_us, payload, .. }) => {
                                recv_frames += 1;
                                let lat = clock.latency_ms(unix_ms_f64(), timestamp_us);
                                let chunk = VideoChunk {
                                    generation,
                                    keyframe,
                                    timestamp_us,
                                    payload,
                                };
                                // Non-blocking send: if decoder falls behind, mark drop and rate-limit keyframe request
                                if video_tx.try_send(chunk).is_err() {
                                    dropped_video.store(true, Ordering::Release);
                                    if last_kf_req.is_none_or(|t| t.elapsed() >= Duration::from_millis(250)) {
                                        last_kf_req = Some(Instant::now());
                                        let _ = write.send(Message::Text(r#"{"keyframe":true}"#.into())).await;
                                    }
                                }
                                let elapsed = stats_since.elapsed().as_secs_f32();
                                if elapsed >= 1.0 {
                                    let mut s = snapshot.lock().unwrap_or_else(|e| e.into_inner());
                                    s.recv_fps = recv_frames as f32 / elapsed;
                                    s.mbps = (recv_bytes as f32 * 8.0) / elapsed / 1_000_000.0;
                                    if lat.is_some() {
                                        s.recv_latency_ms = lat;
                                    }
                                    recv_frames = 0;
                                    recv_bytes = 0;
                                    stats_since = Instant::now();
                                }
                            }
                            Some(BinaryPacket::Audio { pcm_s16le, .. }) => {
                                audio_cb(&pcm_s16le);
                            }
                            None => {}
                        }
                    }
                    Some(Ok(Message::Ping(p))) => {
                        let _ = write.send(Message::Pong(p)).await;
                    }
                    Some(Ok(Message::Close(_))) | Some(Err(_)) | None => break,
                    _ => {}
                }
            }
        }

        if let Some(new_url) = switch_url {
            current_url = Some(new_url);
        } else {
            snapshot.lock().unwrap_or_else(|e| e.into_inner()).connected = false;
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    }
}
