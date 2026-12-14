//! Cross-platform font loader and anti-aliased RGBA text rasterizer for the
//! in-VR UI panel (supports CJK + Latin via `ab_glyph`, with a built-in ASCII
//! fallback if no system font is found).

use ab_glyph::{Font, FontVec, PxScale, ScaleFont};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextAlign {
    Left,
    Center,
}

/// Loaded font stack (primary + optional fallback).
pub struct FontSet {
    fonts: Vec<FontVec>,
}

impl FontSet {
    /// Load CJK and Latin fonts from standard system locations (Linux, Windows, Android).
    pub fn load_system() -> Self {
        let mut fonts = Vec::new();
        let mut seen = std::collections::HashSet::<(PathBuf, u32)>::new();
        let mut have_latin = false;
        let mut have_cjk = false;

        for (path, index) in candidate_font_paths() {
            if !path.is_file() || !seen.insert((path.clone(), index)) {
                continue;
            }
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let Ok(font) = FontVec::try_from_vec_and_index(bytes, index) else {
                continue;
            };
            let latin_ok = can_outline(&font, 'A');
            let cjk_ok = can_outline(&font, '中');
            if !latin_ok && !cjk_ok {
                tracing::debug!(
                    font = %path.display(),
                    index,
                    "skipping font (cannot outline Latin or CJK glyphs in ab_glyph)"
                );
                continue;
            }
            // Keep at most one Latin-only primary font, plus keep searching until we find
            // a rasterizable CJK font (e.g. skipping CFF2 variable fonts ab_glyph can't outline).
            let useful = (!have_latin && latin_ok) || (!have_cjk && cjk_ok);
            if !useful {
                continue;
            }
            tracing::info!(
                font = %path.display(),
                index,
                latin = latin_ok,
                cjk = cjk_ok,
                "loaded UI font"
            );
            have_latin |= latin_ok;
            have_cjk |= cjk_ok;
            fonts.push(font);
            if have_latin && have_cjk {
                break;
            }
        }
        if fonts.is_empty() {
            tracing::warn!("no system font found; using built-in ASCII fallback font");
        } else if !have_cjk {
            tracing::warn!("no rasterizable CJK system font found; UI will fall back to English");
        }
        Self { fonts }
    }

    pub fn has_cjk(&self) -> bool {
        self.fonts.iter().any(|f| can_outline(f, '中'))
    }

    fn pick_font(&self, ch: char) -> Option<&FontVec> {
        if ch.is_whitespace() {
            return self
                .fonts
                .iter()
                .find(|f| f.glyph_id(ch).0 != 0)
                .or_else(|| self.fonts.first());
        }
        self.fonts
            .iter()
            .find(|f| can_outline(f, ch))
            .or_else(|| self.fonts.iter().find(|f| f.glyph_id(ch).0 != 0))
            .or_else(|| self.fonts.first())
    }

    /// Measure text advance width in pixels at `size` px.
    pub fn measure(&self, text: &str, size: f32) -> f32 {
        if self.fonts.is_empty() {
            return text.chars().count() as f32 * (size * 0.56);
        }
        let scale = PxScale::from(size);
        let mut width = 0.0f32;
        for ch in text.chars() {
            if let Some(font) = self.pick_font(ch) {
                let scaled = font.as_scaled(scale);
                width += scaled.h_advance(font.glyph_id(ch));
            }
        }
        width
    }

    /// Draw UTF-8 text into an RGBA8 canvas (`width x height`), vertically centered at `y_mid`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_text(
        &self,
        rgba: &mut [u8],
        canvas_w: u32,
        canvas_h: u32,
        text: &str,
        x: f32,
        y_mid: f32,
        size: f32,
        color: [u8; 4],
        align: TextAlign,
    ) {
        if text.is_empty() {
            return;
        }
        let total_w = self.measure(text, size);
        let start_x = match align {
            TextAlign::Left => x,
            TextAlign::Center => x - total_w * 0.5,
        };

        if self.fonts.is_empty() {
            draw_fallback_ascii(rgba, canvas_w, canvas_h, text, start_x, y_mid, size, color);
            return;
        }

        let scale = PxScale::from(size);
        let baseline = {
            let scaled = self.fonts[0].as_scaled(scale);
            y_mid + (scaled.ascent() + scaled.descent()) * 0.5
        };

        let mut cursor_x = start_x;
        for ch in text.chars() {
            let Some(font) = self.pick_font(ch) else {
                continue;
            };
            let scaled = font.as_scaled(scale);
            let gid = font.glyph_id(ch);
            let glyph = gid.with_scale_and_position(scale, ab_glyph::point(cursor_x, baseline));
            if let Some(outlined) = font.outline_glyph(glyph) {
                let bounds = outlined.px_bounds();
                let x0 = bounds.min.x.floor() as i32;
                let y0 = bounds.min.y.floor() as i32;
                outlined.draw(|gx, gy, cov| {
                    let px = x0 + gx as i32;
                    let py = y0 + gy as i32;
                    if px < 0 || py < 0 || px >= canvas_w as i32 || py >= canvas_h as i32 {
                        return;
                    }
                    let a = (cov.clamp(0.0, 1.0) * (color[3] as f32 / 255.0)).clamp(0.0, 1.0);
                    if a <= 0.002 {
                        return;
                    }
                    blend_pixel(
                        rgba,
                        canvas_w,
                        px as u32,
                        py as u32,
                        color[0],
                        color[1],
                        color[2],
                        a,
                    );
                });
            }
            cursor_x += scaled.h_advance(gid);
        }
    }
}

pub(crate) fn blend_pixel(
    rgba: &mut [u8],
    width: u32,
    x: u32,
    y: u32,
    r: u8,
    g: u8,
    b: u8,
    alpha: f32,
) {
    let idx = ((y * width + x) * 4) as usize;
    if idx + 3 >= rgba.len() {
        return;
    }
    let dst_a = rgba[idx + 3] as f32 / 255.0;
    let out_a = alpha + dst_a * (1.0 - alpha);
    if out_a <= 1e-5 {
        return;
    }
    let mix = |src: u8, dst: u8| -> u8 {
        let v = (src as f32 * alpha + dst as f32 * dst_a * (1.0 - alpha)) / out_a;
        v.round().clamp(0.0, 255.0) as u8
    };
    rgba[idx] = mix(r, rgba[idx]);
    rgba[idx + 1] = mix(g, rgba[idx + 1]);
    rgba[idx + 2] = mix(b, rgba[idx + 2]);
    rgba[idx + 3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
}

fn can_outline(font: &FontVec, ch: char) -> bool {
    let gid = font.glyph_id(ch);
    if gid.0 == 0 {
        return false;
    }
    font.outline_glyph(gid.with_scale_and_position(PxScale::from(24.0), ab_glyph::point(0.0, 0.0)))
        .is_some()
}

fn candidate_font_paths() -> Vec<(PathBuf, u32)> {
    let mut paths = Vec::new();
    if let Ok(env_font) = std::env::var("IVR_FONT") {
        paths.push((PathBuf::from(env_font), 0));
    }

    #[cfg(target_os = "android")]
    {
        for p in [
            "/system/fonts/NotoSansCJK-Regular.ttc",
            "/system/fonts/NotoSansSC-Regular.otf",
            "/system/fonts/NotoSansHans-Regular.otf",
            "/system/fonts/DroidSansFallback.ttf",
            "/system/fonts/Roboto-Regular.ttf",
        ] {
            paths.push((PathBuf::from(p), 0));
        }
    }

    #[cfg(windows)]
    {
        let root = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".into());
        let dir = std::path::Path::new(&root).join("Fonts");
        for name in [
            "msyh.ttc",
            "msyh.ttf",
            "Deng.ttf",
            "simhei.ttf",
            "segoeui.ttf",
            "arial.ttf",
        ] {
            paths.push((dir.join(name), 0));
        }
    }

    #[cfg(target_os = "linux")]
    {
        let parse_fc_line = |line: &str| -> Option<(PathBuf, u32)> {
            let mut parts = line.trim().split('\t');
            let file = parts.next()?.trim();
            if file.is_empty() {
                return None;
            }
            let lower = file.to_ascii_lowercase();
            if !(lower.ends_with(".ttf") || lower.ends_with(".otf") || lower.ends_with(".ttc")) {
                return None;
            }
            let idx = parts
                .next()
                .and_then(|s| s.trim().parse::<u32>().ok())
                .unwrap_or(0);
            Some((PathBuf::from(file), idx))
        };

        // Prefer a crisp Latin sans-serif first, then CJK fonts with explicit charset=4e2d ('中').
        for query in ["sans-serif", ":lang=zh-cn:charset=4e2d", "sans-serif:lang=zh-cn"] {
            if let Ok(output) = std::process::Command::new("fc-match")
                .args(["-f", "%{file}\t%{index}\n", query])
                .output()
            {
                if output.status.success() {
                    if let Some(hit) = parse_fc_line(&String::from_utf8_lossy(&output.stdout)) {
                        paths.push(hit);
                    }
                }
            }
        }
        // Enumerate all fontconfig CJK outline fonts so if the primary CJK match is an
        // unsupported CFF2 variable font (e.g. NotoSansCJK-VF.otf.ttc), we cleanly fall back
        // to another installed CJK outline font (static Noto CJK, WenQuanYi, Unifont, etc.).
        if let Ok(output) = std::process::Command::new("fc-list")
            .args([":lang=zh", "-f", "%{file}\t%{index}\n"])
            .output()
        {
            if output.status.success() {
                let mut cjk_list: Vec<(PathBuf, u32)> = String::from_utf8_lossy(&output.stdout)
                    .lines()
                    .filter_map(parse_fc_line)
                    .collect();
                cjk_list.sort_by_key(|(p, idx)| {
                    let s = p.to_string_lossy().to_ascii_lowercase();
                    let prio = if s.contains("notosanscjk") && !s.contains("-vf") {
                        0
                    } else if s.contains("wqy") || s.contains("sourcehansans") {
                        1
                    } else if s.contains("notosanscjk") {
                        2
                    } else if s.contains("notoserifcjk") {
                        3
                    } else if s.contains("unifont") {
                        4
                    } else {
                        5
                    };
                    (prio, s, *idx)
                });
                paths.extend(cjk_list);
            }
        }
        for p in [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/wenquanyi/wqy-microhei/wqy-microhei.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/run/current-system/sw/share/X11/fonts/DejaVuSans.ttf",
        ] {
            paths.push((PathBuf::from(p), 0));
        }
    }

    paths
}

/// Minimal crisp 5x7 ASCII bitmap fallback when no TrueType/OpenType font exists.
fn draw_fallback_ascii(
    rgba: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    text: &str,
    start_x: f32,
    y_mid: f32,
    size: f32,
    color: [u8; 4],
) {
    let scale = (size / 8.0).max(1.0);
    let top_y = y_mid - 3.5 * scale;
    let alpha = color[3] as f32 / 255.0;
    let mut cx = start_x;
    for ch in text.chars() {
        let bits = ascii_5x7(ch);
        for (row, &row_bits) in bits.iter().enumerate() {
            for col in 0..5 {
                if (row_bits >> (4 - col)) & 1 == 0 {
                    continue;
                }
                let x0 = (cx + col as f32 * scale).floor() as i32;
                let y0 = (top_y + row as f32 * scale).floor() as i32;
                let x1 = (cx + (col + 1) as f32 * scale).ceil() as i32;
                let y1 = (top_y + (row + 1) as f32 * scale).ceil() as i32;
                for py in y0..y1 {
                    for px in x0..x1 {
                        if px >= 0 && py >= 0 && px < canvas_w as i32 && py < canvas_h as i32 {
                            blend_pixel(
                                rgba,
                                canvas_w,
                                px as u32,
                                py as u32,
                                color[0],
                                color[1],
                                color[2],
                                alpha,
                            );
                        }
                    }
                }
            }
        }
        cx += 6.0 * scale;
    }
}

fn ascii_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '-' | '−' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        ' ' => [0; 7],
        _ => [0x0E, 0x11, 0x02, 0x04, 0x04, 0x00, 0x04],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_system_fonts_smoke() {
        let fs = FontSet::load_system();
        eprintln!("loaded {} fonts, has_cjk={}", fs.fonts.len(), fs.has_cjk());
        let mut rgba = vec![0u8; 256 * 64 * 4];
        fs.draw_text(&mut rgba, 256, 64, "测试 Test 123", 10.0, 32.0, 28.0, [255, 255, 255, 255], TextAlign::Left);
        let non_zero = rgba.iter().filter(|&&b| b > 0).count();
        eprintln!("rasterized non-zero bytes: {non_zero}");
        assert!(non_zero > 0);
    }
}
