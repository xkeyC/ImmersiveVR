//! Low-latency 48 kHz stereo S16LE audio playback using Android NDK `AAudio`.

#![cfg(target_os = "android")]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex,
};

#[repr(C)]
struct AAudioStreamBuilder {
    _private: [u8; 0],
}

#[repr(C)]
struct AAudioStream {
    _private: [u8; 0],
}

type AAudioDataCallback = extern "C" fn(
    stream: *mut AAudioStream,
    user_data: *mut c_void,
    audio_data: *mut c_void,
    num_frames: i32,
) -> i32;

const AAUDIO_OK: i32 = 0;
const AAUDIO_DIRECTION_OUTPUT: i32 = 0;
const AAUDIO_SHARING_MODE_SHARED: i32 = 1;
const AAUDIO_FORMAT_PCM_I16: i32 = 1;
const AAUDIO_PERFORMANCE_MODE_LOW_LATENCY: i32 = 12;
const AAUDIO_CALLBACK_RESULT_CONTINUE: i32 = 0;

#[link(name = "aaudio")]
extern "C" {
    fn AAudio_createStreamBuilder(builder: *mut *mut AAudioStreamBuilder) -> i32;
    fn AAudioStreamBuilder_setDirection(builder: *mut AAudioStreamBuilder, direction: i32);
    fn AAudioStreamBuilder_setSampleRate(builder: *mut AAudioStreamBuilder, sample_rate: i32);
    fn AAudioStreamBuilder_setChannelCount(builder: *mut AAudioStreamBuilder, channel_count: i32);
    fn AAudioStreamBuilder_setFormat(builder: *mut AAudioStreamBuilder, format: i32);
    fn AAudioStreamBuilder_setSharingMode(builder: *mut AAudioStreamBuilder, sharing_mode: i32);
    fn AAudioStreamBuilder_setPerformanceMode(builder: *mut AAudioStreamBuilder, mode: i32);
    fn AAudioStreamBuilder_setDataCallback(
        builder: *mut AAudioStreamBuilder,
        callback: AAudioDataCallback,
        user_data: *mut c_void,
    );
    fn AAudioStreamBuilder_openStream(
        builder: *mut AAudioStreamBuilder,
        stream: *mut *mut AAudioStream,
    ) -> i32;
    fn AAudioStreamBuilder_delete(builder: *mut AAudioStreamBuilder) -> i32;
    fn AAudioStream_requestStart(stream: *mut AAudioStream) -> i32;
    fn AAudioStream_requestStop(stream: *mut AAudioStream) -> i32;
    fn AAudioStream_close(stream: *mut AAudioStream) -> i32;
}

const SAMPLE_RATE: usize = 48_000;
const CHANNELS: usize = 2;
/// Max buffered samples before trimming (~100 ms stereo = 9600 samples).
const MAX_SAMPLES: usize = (SAMPLE_RATE * CHANNELS) / 10;
/// Trim back to ~25 ms when overloaded so audio never drifts behind video.
const TARGET_SAMPLES: usize = (SAMPLE_RATE * CHANNELS) / 40;

struct AudioRing {
    samples: Mutex<VecDeque<i16>>,
    underruns: AtomicU64,
}

impl AudioRing {
    fn push(&self, pcm: &[i16]) {
        let mut q = self.samples.lock().unwrap_or_else(|e| e.into_inner());
        q.extend(pcm.iter().copied());
        if q.len() > MAX_SAMPLES {
            let excess = q.len() - TARGET_SAMPLES;
            q.drain(..excess);
        }
    }

    fn buffered_ms(&self) -> f32 {
        let len = self.samples.lock().unwrap_or_else(|e| e.into_inner()).len();
        (len as f32) / (SAMPLE_RATE * CHANNELS) as f32 * 1000.0
    }
}

extern "C" fn data_callback(
    _stream: *mut AAudioStream,
    user_data: *mut c_void,
    audio_data: *mut c_void,
    num_frames: i32,
) -> i32 {
    if user_data.is_null() || audio_data.is_null() || num_frames <= 0 {
        return AAUDIO_CALLBACK_RESULT_CONTINUE;
    }
    let ring = unsafe { &*(user_data as *const AudioRing) };
    let needed = (num_frames as usize) * CHANNELS;
    let out = unsafe { std::slice::from_raw_parts_mut(audio_data.cast::<i16>(), needed) };
    let mut q = ring.samples.lock().unwrap_or_else(|e| e.into_inner());
    let mut filled = 0;
    while filled < needed {
        if let Some(s) = q.pop_front() {
            out[filled] = s;
            filled += 1;
        } else {
            break;
        }
    }
    if filled < needed {
        out[filled..].fill(0);
        if filled > 0 {
            ring.underruns.fetch_add(1, Ordering::Relaxed);
        }
    }
    AAUDIO_CALLBACK_RESULT_CONTINUE
}

pub struct AudioPlayer {
    stream: *mut AAudioStream,
    ring: Arc<AudioRing>,
    /// Raw Arc pointer kept alive until `AAudioStream_close` completes in Drop.
    user_data: *const AudioRing,
}

// SAFETY: AAudio stream lifecycle is controlled from the owner; `ring` is Arc-shared.
unsafe impl Send for AudioPlayer {}

impl AudioPlayer {
    pub fn start() -> Option<Self> {
        let ring = Arc::new(AudioRing {
            samples: Mutex::new(VecDeque::with_capacity(MAX_SAMPLES)),
            underruns: AtomicU64::new(0),
        });
        let user_data = Arc::into_raw(ring.clone());
        let mut builder: *mut AAudioStreamBuilder = std::ptr::null_mut();
        let mut stream: *mut AAudioStream = std::ptr::null_mut();
        unsafe {
            if AAudio_createStreamBuilder(&mut builder) != AAUDIO_OK || builder.is_null() {
                drop(Arc::from_raw(user_data));
                tracing::warn!("AAudio_createStreamBuilder failed");
                return None;
            }
            AAudioStreamBuilder_setDirection(builder, AAUDIO_DIRECTION_OUTPUT);
            AAudioStreamBuilder_setSampleRate(builder, SAMPLE_RATE as i32);
            AAudioStreamBuilder_setChannelCount(builder, CHANNELS as i32);
            AAudioStreamBuilder_setFormat(builder, AAUDIO_FORMAT_PCM_I16);
            AAudioStreamBuilder_setSharingMode(builder, AAUDIO_SHARING_MODE_SHARED);
            AAudioStreamBuilder_setPerformanceMode(builder, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
            AAudioStreamBuilder_setDataCallback(builder, data_callback, user_data as *mut c_void);
            let open_res = AAudioStreamBuilder_openStream(builder, &mut stream);
            AAudioStreamBuilder_delete(builder);
            if open_res != AAUDIO_OK || stream.is_null() {
                drop(Arc::from_raw(user_data));
                tracing::warn!(open_res, "AAudioStreamBuilder_openStream failed");
                return None;
            }
            let start_res = AAudioStream_requestStart(stream);
            if start_res != AAUDIO_OK {
                AAudioStream_close(stream);
                drop(Arc::from_raw(user_data));
                tracing::warn!(start_res, "AAudioStream_requestStart failed");
                return None;
            }
        }
        tracing::info!("AAudio 48 kHz stereo low-latency stream started");
        Some(Self {
            stream,
            ring,
            user_data,
        })
    }

    pub fn writer(&self) -> Arc<dyn Fn(&[i16]) + Send + Sync> {
        let ring = self.ring.clone();
        Arc::new(move |pcm: &[i16]| ring.push(pcm))
    }

    pub fn stats(&self) -> (f32, u64) {
        (
            self.ring.buffered_ms(),
            self.ring.underruns.load(Ordering::Relaxed),
        )
    }
}

impl Drop for AudioPlayer {
    fn drop(&mut self) {
        unsafe {
            let _ = AAudioStream_requestStop(self.stream);
            let _ = AAudioStream_close(self.stream);
            drop(Arc::from_raw(self.user_data));
        }
    }
}
