//! Standalone Android OpenXR APK client for ImmersiveVR (Meta Quest / PICO / Android XR).
//!
//! Connects directly to the `immersive-vr` PC server over LAN WebSocket (or USB
//! `adb reverse`), decodes up to 4K-per-eye H.265 / AV1 via hardware `AMediaCodec`
//! + `AImageReader` -> Vulkan `AHardwareBuffer` zero-copy YCbCr blit, plays
//! low-latency 48 kHz stereo PCM via `AAudio`, and renders on native OpenXR
//! stereo Cylinder/Quad composition layers or curved projection mesh using the
//! shared `ivr-xr-core` engine.

pub mod net;
pub mod protocol;

#[cfg(target_os = "android")]
mod audio;
#[cfg(target_os = "android")]
mod decoder;

#[cfg(target_os = "android")]
mod android_entry {
    use crate::audio::AudioPlayer;
    use crate::decoder::{spawn_decoder_thread, AhbBlitter, DecodedFrame, DecoderShared};
    use crate::net::NetClient;
    use android_activity::{AndroidApp, InputStatus, PollEvent};
    use anyhow::Result;
    use ash::vk;
    use ivr_xr_core::{
        run_xr_session, EyeTarget, FrameInfo, FrameSource, PanelStatus, VkContext, XrAppConfig,
        XrSettings,
    };
    use openxr as xr;
    use std::path::PathBuf;
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };
    use std::time::Duration;

    struct RemoteStreamSource {
        net: Arc<NetClient>,
        audio: Option<AudioPlayer>,
        decoder_shared: Arc<DecoderShared>,
        staged_frame: Option<DecodedFrame>,
        staged_seq: u64,
        blitter: Option<AhbBlitter>,
        vk_handle: Option<()>,
        hdr_min_nits: f32,
        hdr_max_nits: f32,
        _decode_thread: Option<std::thread::JoinHandle<()>>,
        stop: Arc<AtomicBool>,
    }

    impl RemoteStreamSource {
        fn new(initial: &XrSettings, stop: Arc<AtomicBool>) -> Self {
            let audio = AudioPlayer::start();
            let audio_cb: Arc<dyn Fn(&[i16]) + Send + Sync> = match &audio {
                Some(player) => player.writer(),
                None => Arc::new(|_| {}),
            };
            let initial_url = (!initial.server_url.is_empty()).then(|| initial.server_url.clone());
            let net = Arc::new(NetClient::start(initial_url, initial, audio_cb));
            let decoder_shared = Arc::new(DecoderShared::default());

            // Take the video receiver out of NetClient for the dedicated MediaCodec thread.
            let video_rx = {
                let mut guard = net.video_rx.lock().unwrap_or_else(|e| e.into_inner());
                let (_dummy_tx, dummy_rx) = tokio::sync::mpsc::channel(1);
                std::mem::replace(&mut *guard, dummy_rx)
            };
            let info_rx = net.stream_info_rx.clone();
            let net_kf = net.clone();
            let req_kf: Arc<dyn Fn() + Send + Sync> = Arc::new(move || net_kf.request_keyframe());
            let decode_thread = spawn_decoder_thread(
                video_rx,
                info_rx,
                decoder_shared.clone(),
                net.dropped_video.clone(),
                req_kf,
                stop.clone(),
            );

            Self {
                net,
                audio,
                decoder_shared,
                staged_frame: None,
                staged_seq: 0,
                blitter: None,
                vk_handle: None,
                hdr_min_nits: initial.hdr_min_nits,
                hdr_max_nits: initial.hdr_max_nits,
                _decode_thread: Some(decode_thread),
                stop,
            }
        }
    }

    impl FrameSource for RemoteStreamSource {
        fn attach(&mut self, vk: &VkContext) -> Result<()> {
            self.blitter = Some(AhbBlitter::new(vk)?);
            self.vk_handle = Some(());
            Ok(())
        }

        fn on_settings_changed(&mut self, settings: &XrSettings, effective_fps: u32) {
            self.hdr_min_nits = settings.hdr_min_nits;
            self.hdr_max_nits = settings.hdr_max_nits;
            self.net.send_settings(settings, effective_fps);
        }

        fn on_local_hdr_changed(&mut self, min_nits: f32, max_nits: f32) {
            self.hdr_min_nits = min_nits;
            self.hdr_max_nits = max_nits;
        }

        fn on_connect_server(&mut self, url: &str) {
            self.net.connect(url.to_string());
        }

        fn poll(&mut self) -> FrameInfo {
            let snap = self.net.poll_snapshot();
            let dec_err = self
                .decoder_shared
                .error
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let dec_fps = *self
                .decoder_shared
                .decoded_fps
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            // Stage the newest decoded AImage right here in `poll()` and only advance
            // `staged_seq` when a real frame is held, guaranteeing `record_copy_eyes()`
            // always overwrites every acquired OpenXR swapchain image (zero stale-slot flashes).
            if let Some(frame) = self.decoder_shared.take_latest() {
                self.staged_frame = Some(frame);
                self.staged_seq = self.staged_seq.wrapping_add(1).max(1);
            }
            let frame_seq = self.staged_seq;

            let (width, height, target_fps, resolutions, summary, hdr_active, source_hdr) =
                if let Some(info) = &snap.stream_info {
                    let ew = info.layout.left.width as u32;
                    let eh = info.layout.left.height as u32;
                    let lat = snap
                        .recv_latency_ms
                        .map(|v| format!("{v:.0} ms"))
                        .unwrap_or_else(|| "? ms".into());
                    let rtt = snap
                        .rtt_ms
                        .map(|v| format!("{v:.0}"))
                        .unwrap_or_else(|| "?".into());
                    let hdr_tag = if info.hdr { " HDR10" } else { "" };
                    let summary = format!(
                        "{ew}×{eh} {}{hdr_tag} · {dec_fps:.0} fps · {:.1} Mbps · 延迟 {lat} (RTT {rtt})",
                        info.codec.label(),
                        snap.mbps
                    );
                    (
                        ew,
                        eh,
                        info.fps,
                        info.resolutions.clone(),
                        summary,
                        info.hdr,
                        info.source_hdr,
                    )
                } else {
                    (0, 0, 60, vec![1080, 1440, 2160], String::new(), false, false)
                };

            let audio_diag = self
                .audio
                .as_ref()
                .map(|a| {
                    let (ms, gaps) = a.stats();
                    format!("Audio {ms:.0}ms (gaps {gaps})")
                })
                .unwrap_or_default();

            let diagnostics = format!(
                "Recv {:.0} / Dec {dec_fps:.0} fps · {audio_diag}",
                snap.recv_fps
            );

            FrameInfo {
                frame: frame_seq,
                width,
                height,
                target_fps,
                status: PanelStatus {
                    problem: dec_err.or(snap.problem),
                    summary,
                    diagnostics,
                    resolutions,
                    connected_url: snap.connected_url,
                    discovered: snap.discovered,
                    hmd_refresh_hz: None,
                    hdr_active,
                    source_hdr,
                },
            }
        }

        fn record_copy_eyes(
            &mut self,
            vk: &VkContext,
            cmd: vk::CommandBuffer,
            left: EyeTarget,
            right: EyeTarget,
        ) -> Result<Option<vk::ImageLayout>> {
            let Some(frame) = self
                .staged_frame
                .take()
                .or_else(|| self.decoder_shared.take_latest())
            else {
                return Ok(None);
            };
            let Some(blitter) = self.blitter.as_mut() else {
                return Ok(None);
            };
            let ts = blitter.record_blit(
                vk,
                cmd,
                frame,
                left,
                right,
                self.hdr_min_nits,
                self.hdr_max_nits,
            )?;
            self.decoder_shared
                .last_shown_ts_us
                .store(ts, Ordering::Relaxed);
            Ok(Some(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL))
        }

        fn after_gpu_submit(&mut self, vk: &VkContext) {
            if let Some(blitter) = self.blitter.as_mut() {
                blitter.release_in_flight(vk);
            }
        }

        fn detach(&mut self, vk: &VkContext) {
            self.stop.store(true, Ordering::Release);
            self.staged_frame = None;
            if let Some(blitter) = self.blitter.as_mut() {
                blitter.destroy(vk);
            }
            if let Some(t) = self._decode_thread.take() {
                let _ = t.join();
            }
        }
    }

    #[no_mangle]
    pub fn android_main(app: AndroidApp) {
        android_logger::init_once(
            android_logger::Config::default()
                .with_max_level(log::LevelFilter::Info)
                .with_tag("ImmersiveVR"),
        );
        let _ = tracing_subscriber::fmt().with_ansi(false).try_init();
        tracing::info!("ImmersiveVR Android OpenXR starting");

        let settings_dir = app
            .internal_data_path()
            .or_else(|| app.external_data_path())
            .unwrap_or_else(|| PathBuf::from("/data/local/tmp"));
        let settings_path = settings_dir.join("xr_settings.json");
        log::info!("Persistent settings path: {}", settings_path.display());
        let mut initial = XrSettings::load(&settings_path);
        initial.clamp_all();

        let platform_info = unsafe {
            xr::AndroidPlatformInfo::new(app.vm_as_ptr(), app.activity_as_ptr())
        };

        let stop = Arc::new(AtomicBool::new(false));
        let mut source = RemoteStreamSource::new(&initial, stop.clone());
        let app_cfg = XrAppConfig {
            app_name: "ImmersiveVR".into(),
            settings_path,
            is_remote_stream: true,
            initial_settings: Some(initial),
            stop: stop.clone(),
        };

        let mut alive = true;
        let res = run_xr_session(&platform_info, app_cfg, &mut source, || {
            app.poll_events(Some(Duration::ZERO), |event| {
                if let PollEvent::Main(android_activity::MainEvent::Destroy) = event {
                    alive = false;
                }
            });
            // Drain Android AInputQueue events (Volume Up/Down, headset buttons, etc.)
            // and return InputStatus::Unhandled so Android handles system volume keys
            // instead of timing out in InputDispatcher with an ANR after 5 seconds.
            if let Ok(mut iter) = app.input_events_iter() {
                while iter.next(|_| InputStatus::Unhandled) {}
            }
            alive
        });

        stop.store(true, Ordering::Release);
        if let Err(err) = res {
            tracing::error!(error = %format!("{err:#}"), "OpenXR session exited with error");
        }
    }
}
