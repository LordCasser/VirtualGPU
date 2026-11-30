//! Pairwise verdicts (`docs/design.md`): A is faster than B only if A is at
//! least 5% faster in every draw. Anything else is indistinguishable, because
//! profile perturbation does not cover the model's structural error and 5%
//! is the practical band used on hardware.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    AFaster,
    BFaster,
    Indistinguishable,
}

/// Fixed model resolution: `t_slow >= t_fast * 1.05` in every draw.
pub const RESOLUTION: f64 = 1.05;

fn at_least_band_faster(fast: f64, slow: f64) -> bool {
    fast >= 0.0 && fast < slow && fast * RESOLUTION <= slow
}

/// Verdict from the times of A and B under the same draws, in draw order.
pub fn verdict(a: &[f64], b: &[f64]) -> Verdict {
    assert_eq!(a.len(), b.len(), "both variants need the same draws");
    let (mut a_faster, mut b_faster) = (!a.is_empty(), !a.is_empty());
    for (&x, &y) in a.iter().zip(b) {
        a_faster &= at_least_band_faster(x, y);
        b_faster &= at_least_band_faster(y, x);
    }
    match (a_faster, b_faster) {
        (true, _) => Verdict::AFaster,
        (_, true) => Verdict::BFaster,
        _ => Verdict::Indistinguishable,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn needs_five_percent_in_every_draw() {
        assert_eq!(verdict(&[90.0, 94.0], &[100.0, 100.0]), Verdict::AFaster);
        assert_eq!(verdict(&[100.0, 100.0], &[90.0, 94.0]), Verdict::BFaster);
        // One draw inside the band.
        assert_eq!(
            verdict(&[90.0, 96.0], &[100.0, 100.0]),
            Verdict::Indistinguishable
        );
        // Directions disagree.
        assert_eq!(
            verdict(&[90.0, 110.0], &[100.0, 100.0]),
            Verdict::Indistinguishable
        );
        assert_eq!(verdict(&[], &[]), Verdict::Indistinguishable);
    }

    fn swapped(v: Verdict) -> Verdict {
        match v {
            Verdict::AFaster => Verdict::BFaster,
            Verdict::BFaster => Verdict::AFaster,
            Verdict::Indistinguishable => Verdict::Indistinguishable,
        }
    }

    #[test]
    fn is_symmetric_under_swapping_variants() {
        // 3.15_f64 < 3.0_f64 * 1.05_f64 in IEEE-754, whereas (3.15 / 3.0).ln() == 1.05.ln().
        assert_eq!(verdict(&[3.0], &[3.15]), Verdict::Indistinguishable);
        assert_eq!(verdict(&[3.15], &[3.0]), Verdict::Indistinguishable);
        assert_eq!(verdict(&[100.0], &[105.0]), Verdict::AFaster);
        assert_eq!(verdict(&[105.0], &[100.0]), Verdict::BFaster);
        assert_eq!(verdict(&[3.0], &[3.0 * RESOLUTION]), Verdict::AFaster);
        assert_eq!(verdict(&[3.0 * RESOLUTION], &[3.0]), Verdict::BFaster);

        // Sweep boundary and +/-1 ULP pairs across scales, plus non-positive and non-finite inputs.
        let mut z = 0x1234_5678_9abc_def0_u64;
        for i in 0..2000_u64 {
            z = z
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let frac = 1.0 + (z >> 11) as f64 / (1_u64 << 53) as f64;
            let scale = 10_f64.powi((i % 11) as i32 - 1);
            let x = frac * scale;
            let exact = x * RESOLUTION;
            for y in [
                f64::from_bits(exact.to_bits() - 1),
                exact,
                f64::from_bits(exact.to_bits() + 1),
            ] {
                assert_eq!(swapped(verdict(&[x], &[y])), verdict(&[y], &[x]));
            }
        }

        for (x, y) in [
            (0.0, 0.0),
            (0.0, 1.0),
            (-100.0, -90.0),
            (-10.0, 10.0),
            (1.0, f64::INFINITY),
            (f64::INFINITY, f64::INFINITY),
            (1.0, f64::NAN),
        ] {
            assert_eq!(swapped(verdict(&[x], &[y])), verdict(&[y], &[x]));
        }
    }
}
