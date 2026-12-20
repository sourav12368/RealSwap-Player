//! High-speed, rayon-parallel pure-Rust image processing & geometric alignment (RGB24 native).

use nalgebra::{Matrix3, SVD};
use rayon::prelude::*;

/// Standard InsightFace ArcFace 112x112 5-point reference landmarks.
pub const ARCFACE_DST_112: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

/// FFHQ 512x512 normalized 5-point reference template (used by BiSeNet / GFPGAN).
pub const FFHQ_512_TEMPLATE: [[f32; 2]; 5] = [
    [0.37691676, 0.46864664],
    [0.62285697, 0.46912813],
    [0.50123859, 0.61331904],
    [0.39308822, 0.72541100],
    [0.61150205, 0.72490465],
];

#[derive(Clone, Copy, Debug)]
pub enum AlignTemplate {
    Arcface,
    Ffhq,
}

#[inline]
pub fn reference_landmarks(size: usize, template: AlignTemplate) -> [[f32; 2]; 5] {
    let sz = size as f32;
    match template {
        AlignTemplate::Ffhq => FFHQ_512_TEMPLATE.map(|[x, y]| [x * sz, y * sz]),
        AlignTemplate::Arcface => {
            let (ratio, diff_x) = if size % 112 == 0 {
                (sz / 112.0, 0.0)
            } else {
                let r = sz / 128.0;
                (r, 8.0 * r)
            };
            ARCFACE_DST_112.map(|[x, y]| [x * ratio + diff_x, y * ratio])
        }
    }
}

/// 2x3 row-major affine matrix `[[a, b, tx], [c, d, ty]]`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Affine2x3 {
    pub m: [[f32; 3]; 2],
}

impl Affine2x3 {
    #[inline]
    pub fn apply(&self, p: [f32; 2]) -> [f32; 2] {
        [
            self.m[0][0] * p[0] + self.m[0][1] * p[1] + self.m[0][2],
            self.m[1][0] * p[0] + self.m[1][1] * p[1] + self.m[1][2],
        ]
    }

    pub fn inverse(&self) -> Option<Self> {
        let a = self.m[0][0];
        let b = self.m[0][1];
        let tx = self.m[0][2];
        let c = self.m[1][0];
        let d = self.m[1][1];
        let ty = self.m[1][2];
        let det = a * d - b * c;
        if det.abs() < 1e-8 {
            return None;
        }
        let inv = 1.0 / det;
        let ia = d * inv;
        let ib = -b * inv;
        let ic = -c * inv;
        let id = a * inv;
        Some(Self {
            m: [
                [ia, ib, -(ia * tx + ib * ty)],
                [ic, id, -(ic * tx + id * ty)],
            ],
        })
    }
}

/// Packed RGB24 image buffer.
#[derive(Clone, Debug)]
pub struct ImageRgb {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl ImageRgb {
    pub fn zeros(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0u8; width * height * 3],
        }
    }

    #[inline]
    pub fn flip_horizontal(&self) -> Self {
        let w = self.width;
        let h = self.height;
        let mut out = vec![0u8; self.data.len()];
        out.par_chunks_mut(w * 3)
            .enumerate()
            .for_each(|(y, d_row)| {
                let s_row = &self.data[y * w * 3..(y + 1) * w * 3];
                for x in 0..w {
                    let sx = (w - 1 - x) * 3;
                    let dx = x * 3;
                    d_row[dx] = s_row[sx];
                    d_row[dx + 1] = s_row[sx + 1];
                    d_row[dx + 2] = s_row[sx + 2];
                }
            });
        Self {
            width: w,
            height: h,
            data: out,
        }
    }

    pub fn crop_thumb(&self, bbox: [f32; 4], out_size: usize) -> Self {
        let bw = (bbox[2] - bbox[0]).max(8.0);
        let bh = (bbox[3] - bbox[1]).max(8.0);
        let x1 = (bbox[0] - bw * 0.18).max(0.0) as usize;
        let y1 = (bbox[1] - bh * 0.18).max(0.0) as usize;
        let x2 = ((bbox[2] + bw * 0.18).min(self.width as f32) as usize).max(x1 + 1);
        let y2 = ((bbox[3] + bh * 0.18).min(self.height as f32) as usize).max(y1 + 1);
        let cw = x2 - x1;
        let ch = y2 - y1;
        let mut crop = ImageRgb::zeros(cw, ch);
        for y in 0..ch {
            let src_start = ((y1 + y) * self.width + x1) * 3;
            let dst_start = y * cw * 3;
            crop.data[dst_start..dst_start + cw * 3]
                .copy_from_slice(&self.data[src_start..src_start + cw * 3]);
        }
        resize_rgb(&crop, out_size, out_size)
    }
}

/// Single-channel `[0, 1]` float mask.
#[derive(Clone, Debug)]
pub struct MaskF32 {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl MaskF32 {
    pub fn filled(width: usize, height: usize, val: f32) -> Self {
        Self {
            width,
            height,
            data: vec![val; width * height],
        }
    }
}

/// Umeyama 2D similarity transform (`src -> dst`).
pub fn estimate_similarity_2d(src: &[[f32; 2]], dst: &[[f32; 2]]) -> Option<Affine2x3> {
    let n = src.len();
    if n < 2 || n != dst.len() {
        return None;
    }
    let nf = n as f64;
    let mut sm = [0.0f64; 2];
    let mut dm = [0.0f64; 2];
    for i in 0..n {
        sm[0] += src[i][0] as f64;
        sm[1] += src[i][1] as f64;
        dm[0] += dst[i][0] as f64;
        dm[1] += dst[i][1] as f64;
    }
    sm[0] /= nf;
    sm[1] /= nf;
    dm[0] /= nf;
    dm[1] /= nf;

    let mut cov = [[0.0f64; 2]; 2];
    let mut src_var = 0.0f64;
    for i in 0..n {
        let sx = src[i][0] as f64 - sm[0];
        let sy = src[i][1] as f64 - sm[1];
        let dx = dst[i][0] as f64 - dm[0];
        let dy = dst[i][1] as f64 - dm[1];
        cov[0][0] += dx * sx;
        cov[0][1] += dx * sy;
        cov[1][0] += dy * sx;
        cov[1][1] += dy * sy;
        src_var += sx * sx + sy * sy;
    }
    if src_var < 1e-8 {
        return None;
    }
    cov[0][0] /= nf;
    cov[0][1] /= nf;
    cov[1][0] /= nf;
    cov[1][1] /= nf;
    src_var /= nf;

    let m = Matrix3::new(
        cov[0][0], cov[0][1], 0.0,
        cov[1][0], cov[1][1], 0.0,
        0.0,       0.0,       0.0,
    );
    let svd = SVD::new(m.fixed_view::<2, 2>(0, 0).into_owned(), true, true);
    let (Some(u), Some(v_t)) = (svd.u, svd.v_t) else {
        return None;
    };
    let s = svd.singular_values;

    let det = (u * v_t).determinant();
    let d_sign = if det < 0.0 { -1.0 } else { 1.0 };
    let mut diag_d = nalgebra::Matrix2::identity();
    diag_d[(1, 1)] = d_sign;
    let r = u * diag_d * v_t;
    let scale = (s[0] + s[1] * d_sign) / src_var;
    let a = scale * r[(0, 0)];
    let b = scale * r[(0, 1)];
    let c = scale * r[(1, 0)];
    let d = scale * r[(1, 1)];
    let tx = dm[0] - (a * sm[0] + b * sm[1]);
    let ty = dm[1] - (c * sm[0] + d * sm[1]);

    Some(Affine2x3 {
        m: [
            [a as f32, b as f32, tx as f32],
            [c as f32, d as f32, ty as f32],
        ],
    })
}

/// Bilinear resize for RGB24 images, parallelized across rows via Rayon.
pub fn resize_rgb(src: &ImageRgb, dst_w: usize, dst_h: usize) -> ImageRgb {
    if src.width == dst_w && src.height == dst_h {
        return src.clone();
    }
    let sw = src.width;
    let sh = src.height;
    let mut out = vec![0u8; dst_w * dst_h * 3];
    if sw == 0 || sh == 0 || dst_w == 0 || dst_h == 0 {
        return ImageRgb {
            width: dst_w,
            height: dst_h,
            data: out,
        };
    }

    let x_ratio = sw as f32 / dst_w as f32;
    let y_ratio = sh as f32 / dst_h as f32;
    let max_x = (sw - 1) as f32;
    let max_y = (sh - 1) as f32;

    out.par_chunks_mut(dst_w * 3)
        .enumerate()
        .for_each(|(dy, row)| {
            let sy = ((dy as f32 + 0.5) * y_ratio - 0.5).clamp(0.0, max_y);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let fy = sy - y0 as f32;
            let wy0 = 1.0 - fy;
            let r0 = &src.data[y0 * sw * 3..(y0 + 1) * sw * 3];
            let r1 = &src.data[y1 * sw * 3..(y1 + 1) * sw * 3];

            for dx in 0..dst_w {
                let sx = ((dx as f32 + 0.5) * x_ratio - 0.5).clamp(0.0, max_x);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let fx = sx - x0 as f32;
                let wx0 = 1.0 - fx;

                let i00 = x0 * 3;
                let i10 = x1 * 3;
                let w00 = wx0 * wy0;
                let w10 = fx * wy0;
                let w01 = wx0 * fy;
                let w11 = fx * fy;

                let o = dx * 3;
                for c in 0..3 {
                    let v = r0[i00 + c] as f32 * w00
                        + r0[i10 + c] as f32 * w10
                        + r1[i00 + c] as f32 * w01
                        + r1[i10 + c] as f32 * w11;
                    row[o + c] = (v + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        });

    ImageRgb {
        width: dst_w,
        height: dst_h,
        data: out,
    }
}

/// Bilinear resize for single-channel float mask.
pub fn resize_mask(src: &MaskF32, dst_w: usize, dst_h: usize) -> MaskF32 {
    if src.width == dst_w && src.height == dst_h {
        return src.clone();
    }
    let sw = src.width;
    let sh = src.height;
    let mut out = vec![0.0f32; dst_w * dst_h];
    if sw == 0 || sh == 0 || dst_w == 0 || dst_h == 0 {
        return MaskF32 {
            width: dst_w,
            height: dst_h,
            data: out,
        };
    }
    let xr = sw as f32 / dst_w as f32;
    let yr = sh as f32 / dst_h as f32;
    let max_x = (sw - 1) as f32;
    let max_y = (sh - 1) as f32;
    for dy in 0..dst_h {
        let sy = ((dy as f32 + 0.5) * yr - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f32;
        for dx in 0..dst_w {
            let sx = ((dx as f32 + 0.5) * xr - 0.5).clamp(0.0, max_x);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f32;
            let v00 = src.data[y0 * sw + x0];
            let v10 = src.data[y0 * sw + x1];
            let v01 = src.data[y1 * sw + x0];
            let v11 = src.data[y1 * sw + x1];
            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            out[dy * dst_w + dx] = top + (bot - top) * fy;
        }
    }
    MaskF32 {
        width: dst_w,
        height: dst_h,
        data: out,
    }
}

/// Align a face crop using 5-point Umeyama similarity transform. Returns `(aligned_crop, forward_m)`.
pub fn align_face(
    src: &ImageRgb,
    kps5: &[[f32; 2]; 5],
    size: usize,
    template: AlignTemplate,
) -> Option<(ImageRgb, Affine2x3)> {
    let dst = reference_landmarks(size, template);
    let m = estimate_similarity_2d(kps5, &dst)?;
    let inv = m.inverse()?;
    let crop = warp_affine_rgb(src, &inv, size, size);
    Some((crop, m))
}

/// Sample source image at inverse-affine coordinates `(inv_m * [dx, dy])`.
pub fn warp_affine_rgb(src: &ImageRgb, inv_m: &Affine2x3, dst_w: usize, dst_h: usize) -> ImageRgb {
    let sw = src.width as f32;
    let sh = src.height as f32;
    let max_x = (src.width.saturating_sub(1)) as f32;
    let max_y = (src.height.saturating_sub(1)) as f32;
    let mut out = vec![0u8; dst_w * dst_h * 3];

    let a = inv_m.m[0][0];
    let b = inv_m.m[0][1];
    let tx = inv_m.m[0][2];
    let c = inv_m.m[1][0];
    let d = inv_m.m[1][1];
    let ty = inv_m.m[1][2];

    for dy in 0..dst_h {
        let dyf = dy as f32;
        let base_x = b * dyf + tx;
        let base_y = d * dyf + ty;
        let row = &mut out[dy * dst_w * 3..(dy + 1) * dst_w * 3];
        for dx in 0..dst_w {
            let dxf = dx as f32;
            let sx = base_x + a * dxf;
            let sy = base_y + c * dxf;
            if sx < -0.5 || sy < -0.5 || sx >= sw - 0.5 || sy >= sh - 0.5 {
                continue;
            }
            let cx = sx.clamp(0.0, max_x);
            let cy = sy.clamp(0.0, max_y);
            let x0 = cx.floor() as usize;
            let y0 = cy.floor() as usize;
            let x1 = (x0 + 1).min(src.width - 1);
            let y1 = (y0 + 1).min(src.height - 1);
            let fx = cx - x0 as f32;
            let fy = cy - y0 as f32;
            let i00 = (y0 * src.width + x0) * 3;
            let i10 = (y0 * src.width + x1) * 3;
            let i01 = (y1 * src.width + x0) * 3;
            let i11 = (y1 * src.width + x1) * 3;
            let o = dx * 3;
            for ch in 0..3 {
                let top = src.data[i00 + ch] as f32 + (src.data[i10 + ch] as f32 - src.data[i00 + ch] as f32) * fx;
                let bot = src.data[i01 + ch] as f32 + (src.data[i11 + ch] as f32 - src.data[i01 + ch] as f32) * fx;
                row[o + ch] = (top + (bot - top) * fy + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
    }
    ImageRgb {
        width: dst_w,
        height: dst_h,
        data: out,
    }
}

/// Smooth soft elliptical face mask in `[0, 1]` with configurable feathering.
pub fn build_ellipse_mask(size: usize, feather: f32) -> MaskF32 {
    let mut data = vec![0.0f32; size * size];
    let cx = (size as f32) * 0.5;
    let cy = (size as f32) * 0.51;
    let rx = (size as f32) * 0.40;
    let ry = (size as f32) * 0.44;
    let inner = (1.0 - feather.clamp(0.05, 0.45) * 1.6).clamp(0.30, 0.90);
    for y in 0..size {
        let dy = (y as f32 - cy) / ry;
        for x in 0..size {
            let dx = (x as f32 - cx) / rx;
            let r = (dx * dx + dy * dy).sqrt();
            let v = if r <= inner {
                1.0
            } else if r >= 1.0 {
                0.0
            } else {
                let t = (r - inner) / (1.0 - inner);
                0.5 * (1.0 + (std::f32::consts::PI * t).cos())
            };
            data[y * size + x] = v;
        }
    }
    MaskF32 {
        width: size,
        height: size,
        data,
    }
}

/// Fast separable box blur (3-pass approximates Gaussian) for masks.
pub fn blur_mask(mask: &MaskF32, radius: usize) -> MaskF32 {
    if radius == 0 || mask.width < 3 || mask.height < 3 {
        return mask.clone();
    }
    let w = mask.width;
    let h = mask.height;
    let mut src = mask.data.clone();
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    let r = radius as isize;
    let norm = 1.0 / (2 * radius + 1) as f32;

    for _pass in 0..2 {
        // Horizontal
        for y in 0..h {
            let row = y * w;
            let mut sum = 0.0f32;
            for k in -r..=r {
                let x = k.clamp(0, (w - 1) as isize) as usize;
                sum += src[row + x];
            }
            for x in 0..w {
                tmp[row + x] = sum * norm;
                let x_add = (x as isize + r + 1).clamp(0, (w - 1) as isize) as usize;
                let x_sub = (x as isize - r).clamp(0, (w - 1) as isize) as usize;
                sum += src[row + x_add] - src[row + x_sub];
            }
        }
        // Vertical
        for x in 0..w {
            let mut sum = 0.0f32;
            for k in -r..=r {
                let y = k.clamp(0, (h - 1) as isize) as usize;
                sum += tmp[y * w + x];
            }
            for y in 0..h {
                dst[y * w + x] = sum * norm;
                let y_add = (y as isize + r + 1).clamp(0, (h - 1) as isize) as usize;
                let y_sub = (y as isize - r).clamp(0, (h - 1) as isize) as usize;
                sum += tmp[y_add * w + x] - tmp[y_sub * w + x];
            }
        }
        std::mem::swap(&mut src, &mut dst);
    }
    MaskF32 {
        width: w,
        height: h,
        data: src,
    }
}

/// Fast Reinhard-style color transfer (`RCT`) matching target skin mean/std inside `mask > 0.25`.
pub fn apply_rct_color_match(swapped: &mut ImageRgb, target: &ImageRgb, mask: &MaskF32, strength: f32) {
    let n = swapped.width * swapped.height;
    if n == 0 || target.data.len() != swapped.data.len() || mask.data.len() != n {
        return;
    }
    let mut s_sum = [0.0f64; 3];
    let mut t_sum = [0.0f64; 3];
    let mut w_sum = 0.0f64;
    for i in 0..n {
        let w = mask.data[i] as f64;
        if w > 0.25 {
            let o = i * 3;
            for c in 0..3 {
                s_sum[c] += swapped.data[o + c] as f64 * w;
                t_sum[c] += target.data[o + c] as f64 * w;
            }
            w_sum += w;
        }
    }
    if w_sum < 16.0 {
        return;
    }
    let s_mean = [s_sum[0] / w_sum, s_sum[1] / w_sum, s_sum[2] / w_sum];
    let t_mean = [t_sum[0] / w_sum, t_sum[1] / w_sum, t_sum[2] / w_sum];

    let mut s_var = [0.0f64; 3];
    let mut t_var = [0.0f64; 3];
    for i in 0..n {
        let w = mask.data[i] as f64;
        if w > 0.25 {
            let o = i * 3;
            for c in 0..3 {
                let sd = swapped.data[o + c] as f64 - s_mean[c];
                let td = target.data[o + c] as f64 - t_mean[c];
                s_var[c] += sd * sd * w;
                t_var[c] += td * td * w;
            }
        }
    }
    let mut scale = [1.0f32; 3];
    for c in 0..3 {
        let ss = (s_var[c] / w_sum).sqrt().max(6.0);
        let ts = (t_var[c] / w_sum).sqrt().max(6.0);
        scale[c] = (ts / ss).clamp(0.65, 1.45) as f32;
    }
    let k = strength.clamp(0.0, 1.0);
    for i in 0..n {
        let o = i * 3;
        for c in 0..3 {
            let v = swapped.data[o + c] as f32;
            let m = ((v - s_mean[c] as f32) * scale[c] + t_mean[c] as f32).clamp(0.0, 255.0);
            swapped.data[o + c] = (v * (1.0 - k) + m * k + 0.5).clamp(0.0, 255.0) as u8;
        }
    }
}

#[inline]
fn rgb_to_ycbcr(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    let cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b;
    let cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b;
    (y, cb, cr)
}

#[inline]
fn ycbcr_to_rgb(y: f32, cb: f32, cr: f32) -> (f32, f32, f32) {
    let cb0 = cb - 128.0;
    let cr0 = cr - 128.0;
    let r = y + 1.402 * cr0;
    let g = y - 0.344136 * cb0 - 0.714136 * cr0;
    let b = y + 1.772 * cb0;
    (r, g, b)
}

/// Luminance + chroma LAB-like skin tone matching (preserves facial sharpness while matching lighting).
pub fn apply_lab_color_match(swapped: &mut ImageRgb, target: &ImageRgb, mask: &MaskF32, strength: f32, spatial: bool) {
    let n = swapped.width * swapped.height;
    if n == 0 || target.data.len() != swapped.data.len() || mask.data.len() != n {
        return;
    }
    let mut s_m = [0.0f64; 3];
    let mut t_m = [0.0f64; 3];
    let mut w_sum = 0.0f64;
    for i in 0..n {
        let w = mask.data[i] as f64;
        if w > 0.25 {
            let o = i * 3;
            let (sy, scb, scr) = rgb_to_ycbcr(swapped.data[o] as f32, swapped.data[o + 1] as f32, swapped.data[o + 2] as f32);
            let (ty, tcb, tcr) = rgb_to_ycbcr(target.data[o] as f32, target.data[o + 1] as f32, target.data[o + 2] as f32);
            s_m[0] += sy as f64 * w; s_m[1] += scb as f64 * w; s_m[2] += scr as f64 * w;
            t_m[0] += ty as f64 * w; t_m[1] += tcb as f64 * w; t_m[2] += tcr as f64 * w;
            w_sum += w;
        }
    }
    if w_sum < 16.0 {
        return;
    }
    let s_mean = [s_m[0] / w_sum, s_m[1] / w_sum, s_m[2] / w_sum];
    let t_mean = [t_m[0] / w_sum, t_m[1] / w_sum, t_m[2] / w_sum];
    let dy_shift = (t_mean[0] - s_mean[0]) as f32;
    let dcb_shift = (t_mean[1] - s_mean[1]) as f32;
    let dcr_shift = (t_mean[2] - s_mean[2]) as f32;
    let k = strength.clamp(0.0, 1.0);
    let w_img = swapped.width as f32;
    let h_img = swapped.height as f32;

    // Optional left/right lighting gradient compensation for spatial mode
    let mut left_diff = 0.0f64;
    let mut right_diff = 0.0f64;
    let mut lw = 0.0f64;
    let mut rw = 0.0f64;
    if spatial {
        for y in 0..swapped.height {
            for x in 0..swapped.width {
                let i = y * swapped.width + x;
                let w = mask.data[i] as f64;
                if w > 0.3 {
                    let o = i * 3;
                    let sy = 0.299 * swapped.data[o] as f64 + 0.587 * swapped.data[o + 1] as f64 + 0.114 * swapped.data[o + 2] as f64;
                    let ty = 0.299 * target.data[o] as f64 + 0.587 * target.data[o + 1] as f64 + 0.114 * target.data[o + 2] as f64;
                    let diff = (ty - sy) - (t_mean[0] - s_mean[0]);
                    if x < swapped.width / 2 {
                        left_diff += diff * w;
                        lw += w;
                    } else {
                        right_diff += diff * w;
                        rw += w;
                    }
                }
            }
        }
    }
    let ld = if lw > 8.0 { (left_diff / lw) as f32 } else { 0.0 };
    let rd = if rw > 8.0 { (right_diff / rw) as f32 } else { 0.0 };

    for y in 0..swapped.height {
        let _yf = y as f32 / h_img.max(1.0);
        for x in 0..swapped.width {
            let i = y * swapped.width + x;
            let o = i * 3;
            let (sy, scb, scr) = rgb_to_ycbcr(swapped.data[o] as f32, swapped.data[o + 1] as f32, swapped.data[o + 2] as f32);
            let spatial_bias = if spatial {
                let t = (x as f32 / w_img.max(1.0)).clamp(0.0, 1.0);
                (ld * (1.0 - t) + rd * t).clamp(-22.0, 22.0) * 0.65
            } else {
                0.0
            };
            let ny = sy + (dy_shift + spatial_bias) * k;
            let ncb = scb + dcb_shift * k * 0.9;
            let ncr = scr + dcr_shift * k * 0.9;
            let (r, g, b) = ycbcr_to_rgb(ny, ncb, ncr);
            swapped.data[o] = r.clamp(0.0, 255.0) as u8;
            swapped.data[o + 1] = g.clamp(0.0, 255.0) as u8;
            swapped.data[o + 2] = b.clamp(0.0, 255.0) as u8;
        }
    }
}

/// Composite an aligned swapped face crop back into the full RGB24 frame using the forward affine matrix `fwd_m`
/// (`frame -> crop`), soft mask, and global `swap_strength`.
pub fn blend_crop_into_frame(
    frame: &mut ImageRgb,
    crop: &ImageRgb,
    mask: &MaskF32,
    fwd_m: &Affine2x3,
    swap_strength: f32,
) {
    let Some(inv_m) = fwd_m.inverse() else {
        return;
    };
    let cw = crop.width;
    let ch = crop.height;
    let fw = frame.width;
    let fh = frame.height;
    let strength = swap_strength.clamp(0.0, 1.0);
    if strength <= 0.001 || cw == 0 || ch == 0 {
        return;
    }

    // Compute tight bounding box in frame coordinates from crop corners
    let corners = [
        inv_m.apply([0.0, 0.0]),
        inv_m.apply([cw as f32, 0.0]),
        inv_m.apply([0.0, ch as f32]),
        inv_m.apply([cw as f32, ch as f32]),
    ];
    let x_min = corners.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min).floor().max(0.0) as usize;
    let x_max = corners.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max).ceil().min((fw - 1) as f32) as usize;
    let y_min = corners.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min).floor().max(0.0) as usize;
    let y_max = corners.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max).ceil().min((fh - 1) as f32) as usize;
    if x_min >= x_max || y_min >= y_max {
        return;
    }

    let a = fwd_m.m[0][0];
    let b = fwd_m.m[0][1];
    let tx = fwd_m.m[0][2];
    let c = fwd_m.m[1][0];
    let d = fwd_m.m[1][1];
    let ty = fwd_m.m[1][2];
    let max_cx = (cw - 1) as f32;
    let max_cy = (ch - 1) as f32;

    let roi_h = y_max - y_min + 1;
    let row_stride = fw * 3;
    let start_byte = y_min * row_stride;
    let slice = &mut frame.data[start_byte..start_byte + roi_h * row_stride];

    slice.par_chunks_mut(row_stride)
        .enumerate()
        .for_each(|(ry, f_row)| {
            let fy = (y_min + ry) as f32;
            let bx = b * fy + tx;
            let by = d * fy + ty;
            for fx in x_min..=x_max {
                let fxf = fx as f32;
                let cx = bx + a * fxf;
                let cy = by + c * fxf;
                if cx < 0.0 || cy < 0.0 || cx >= max_cx || cy >= max_cy {
                    continue;
                }
                let x0 = cx.floor() as usize;
                let y0 = cy.floor() as usize;
                let wx = cx - x0 as f32;
                let wy = cy - y0 as f32;
                let m00 = mask.data[y0 * cw + x0];
                let m10 = mask.data[y0 * cw + x0 + 1];
                let m01 = mask.data[(y0 + 1) * cw + x0];
                let m11 = mask.data[(y0 + 1) * cw + x0 + 1];
                let m_top = m00 + (m10 - m00) * wx;
                let m_bot = m01 + (m11 - m01) * wx;
                let alpha = (m_top + (m_bot - m_top) * wy).clamp(0.0, 1.0) * strength;
                if alpha <= 0.004 {
                    continue;
                }
                let inv_a = 1.0 - alpha;
                let i00 = (y0 * cw + x0) * 3;
                let i10 = i00 + 3;
                let i01 = i00 + cw * 3;
                let i11 = i01 + 3;
                let o = fx * 3;
                for ch_i in 0..3 {
                    let top = crop.data[i00 + ch_i] as f32 + (crop.data[i10 + ch_i] as f32 - crop.data[i00 + ch_i] as f32) * wx;
                    let bot = crop.data[i01 + ch_i] as f32 + (crop.data[i11 + ch_i] as f32 - crop.data[i01 + ch_i] as f32) * wx;
                    let s_val = top + (bot - top) * wy;
                    let dst_val = f_row[o + ch_i] as f32;
                    f_row[o + ch_i] = (dst_val * inv_a + s_val * alpha + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        });
}

/// Fast downsampled 64x36 grayscale luminance MAD scene-cut detector.
pub struct SceneCutDetector {
    threshold: f32,
    prev: Option<Vec<u8>>,
}

impl SceneCutDetector {
    pub fn new(threshold: f32) -> Self {
        Self {
            threshold,
            prev: None,
        }
    }

    pub fn reset(&mut self) {
        self.prev = None;
    }

    pub fn is_cut(&mut self, frame: &ImageRgb) -> bool {
        let small = resize_rgb(frame, 64, 36);
        let gray: Vec<u8> = small
            .data
            .chunks_exact(3)
            .map(|p| (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32) as u8)
            .collect();
        let is_cut = if let Some(ref prev) = self.prev {
            let sum: u32 = gray
                .iter()
                .zip(prev.iter())
                .map(|(&a, &b)| (a as i32 - b as i32).unsigned_abs())
                .sum();
            (sum as f32 / gray.len().max(1) as f32) >= self.threshold
        } else {
            false
        };
        self.prev = Some(gray);
        is_cut
    }
}
