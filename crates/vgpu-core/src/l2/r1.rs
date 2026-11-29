//! Same-step reuse between co-resident CTAs, when the whole stage fits L1.

use super::{ChunkKey, L2SplitResult, OpBinding};
use crate::ir::CachePolicy;
use crate::sim::Traffic;
use std::collections::HashMap;
use std::ops::Range;

type TileKey = (u32, u32);

pub(super) fn l1_allocating(policy: CachePolicy) -> bool {
    matches!(policy, CachePolicy::Default | CachePolicy::EvictFirst)
}

struct Stage {
    sm: u32,
    end: u64,
    fits: Vec<Range<u64>>,
    chunks: Vec<ChunkKey>,
}

pub(super) struct Readers {
    pub(super) loads: Vec<OpBinding>,
    pub(super) capacity_bytes: f64,
    prefetch: u64,
    stages: HashMap<TileKey, Stage>,
    readers: HashMap<ChunkKey, Vec<TileKey>>,
}

impl Readers {
    pub(super) fn new(loads: Vec<OpBinding>, prefetch: u64) -> Self {
        Self {
            loads,
            capacity_bytes: 0.0,
            prefetch,
            stages: HashMap::new(),
            readers: HashMap::new(),
        }
    }

    pub(super) fn begin(
        &mut self,
        tile: TileKey,
        sm: u32,
        end: u64,
        mut chunks: Vec<ChunkKey>,
        sector: u64,
    ) {
        if end <= self.prefetch || chunks.is_empty() {
            return;
        }
        chunks.sort_unstable();
        chunks.dedup();
        let fits = fitting_steps(&chunks, self.prefetch..end, sector, self.capacity_bytes);
        for key in &chunks {
            self.readers.entry(*key).or_default().push(tile);
        }
        self.stages.insert(
            tile,
            Stage {
                sm,
                end,
                fits,
                chunks,
            },
        );
    }

    pub(super) fn end(&mut self, tile: TileKey) {
        let Some(stage) = self.stages.remove(&tile) else {
            return;
        };
        for key in stage.chunks {
            if let Some(readers) = self.readers.get_mut(&key) {
                readers.retain(|&reader| reader != tile);
                if readers.is_empty() {
                    self.readers.remove(&key);
                }
            }
        }
    }

    /// The distinct L2 requesters and the current CTA's traffic divisor over
    /// each interval with identical per-step readership.
    pub(super) fn segments(
        &self,
        chunk: &ChunkKey,
        tile: TileKey,
        steps: Range<u64>,
    ) -> Option<Vec<Segment>> {
        let readers = self.readers.get(chunk)?;
        if readers.len() < 2 {
            return None;
        }
        let current = self.stages.get(&tile)?;
        let mut boundaries = vec![steps.start, steps.end];
        for key in readers {
            let stage = &self.stages[key];
            boundaries.push(stage.end.clamp(steps.start, steps.end));
            for fits in &stage.fits {
                boundaries.push(fits.start.clamp(steps.start, steps.end));
                boundaries.push(fits.end.clamp(steps.start, steps.end));
            }
        }
        boundaries.sort_unstable();
        boundaries.dedup();

        let mut grouped = false;
        let mut eligible = HashMap::new();
        let mut segments = Vec::new();
        for pair in boundaries.windows(2) {
            let start = pair[0];
            let mut ineligible = 0;
            eligible.clear();
            for key in readers {
                let stage = &self.stages[key];
                if start < stage.end {
                    if stage.fits.iter().any(|range| range.contains(&start)) {
                        *eligible.entry(stage.sm).or_insert(0_usize) += 1;
                    } else {
                        ineligible += 1;
                    }
                }
            }
            let members = if current.fits.iter().any(|range| range.contains(&start)) {
                eligible.get(&current.sm).copied().unwrap_or(1)
            } else {
                1
            };
            grouped |= eligible.values().any(|&count| count > 1);
            segments.push(Segment {
                steps: pair[1] - start,
                requests: eligible.len() + ineligible,
                members,
            });
        }
        grouped.then_some(segments)
    }
}

pub(super) struct Segment {
    steps: u64,
    requests: usize,
    members: usize,
}

pub(super) fn split(
    segments: &[Segment],
    step_bytes: u64,
    sector_aligned_bytes: u64,
    resident_raw: f64,
    cap_factor: f64,
    near_cliff: bool,
) -> (L2SplitResult, Traffic) {
    let resident = (resident_raw * cap_factor).clamp(0.0, 1.0);
    let miss = (1.0 - resident_raw).clamp(0.0, 1.0);
    let mut traffic = Traffic::default();
    let mut request = Traffic::default();
    for segment in segments {
        let count = segment.requests.max(1) as f64;
        let merged = (miss * (count - 1.0) / count * cap_factor).clamp(0.0, 1.0 - resident);
        let at_levels = |bytes: f64| {
            let hit = bytes * resident;
            let merge = bytes * merged;
            Traffic {
                resident: hit,
                merged: merge,
                dram: (bytes - (hit + merge)).max(0.0),
            }
        };
        let bytes = step_bytes.saturating_mul(segment.steps) as f64;
        traffic = traffic + at_levels(bytes / segment.members as f64);
        request = request + at_levels(bytes);
    }
    let l2_bytes = traffic.resident + traffic.merged;
    (
        L2SplitResult {
            resident_hit_bytes: traffic.resident,
            merged_bytes: traffic.merged,
            l2_bytes,
            dram_bytes: traffic.dram,
            hit_ratio: l2_bytes / (l2_bytes + traffic.dram),
            sector_aligned_bytes,
            near_cliff,
        },
        request,
    )
}

fn fitting_steps(
    chunks: &[ChunkKey],
    steps: Range<u64>,
    sector: u64,
    capacity: f64,
) -> Vec<Range<u64>> {
    let same_translation = chunks.windows(2).all(|pair| {
        pair[0].tensor_idx != pair[1].tensor_idx
            || pair[0].inner_step_byte_stride == pair[1].inner_step_byte_stride
    });
    let sector_aligned = chunks
        .iter()
        .all(|chunk| chunk.inner_step_byte_stride.unsigned_abs() % sector == 0);
    let mut ranges: Vec<Range<u64>> = Vec::new();
    if same_translation && sector_aligned {
        if stage_bytes(chunks, steps.start, sector) as f64 <= capacity {
            ranges.push(steps);
        }
        return ranges;
    }
    for step in steps {
        if stage_bytes(chunks, step, sector) as f64 <= capacity {
            if let Some(last) = ranges.last_mut().filter(|last| last.end == step) {
                last.end += 1;
            } else {
                ranges.push(step..step + 1);
            }
        }
    }
    ranges
}

/// Sector union by tensor, over half-open sector intervals for the rows.
fn stage_bytes(chunks: &[ChunkKey], step: u64, sector: u64) -> u64 {
    let mut rows = Vec::new();
    for chunk in chunks {
        let base = i128::from(chunk.base_byte_offset)
            .saturating_add(i128::from(chunk.inner_step_byte_stride) * i128::from(step));
        for row in 0..chunk.rows {
            let start = base
                .saturating_add(i128::from(row).saturating_mul(i128::from(chunk.row_stride_bytes)));
            let end = start.saturating_add(i128::from(chunk.row_bytes - 1));
            rows.push((
                chunk.tensor_idx,
                start.div_euclid(i128::from(sector)),
                end.div_euclid(i128::from(sector)).saturating_add(1),
            ));
        }
    }
    rows.sort_unstable();
    let mut count = 0_u64;
    let mut previous = None;
    for (tensor, start, end) in rows {
        let start = match previous {
            Some((old_tensor, old_end)) if old_tensor == tensor => start.max(old_end),
            _ => start,
        };
        if end > start {
            let added = u64::try_from(end.saturating_sub(start)).unwrap_or(u64::MAX);
            count = count.saturating_add(added);
            previous = Some((tensor, end));
        }
    }
    count.saturating_mul(sector)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r1_stage_capacity_counts_the_sector_union_at_each_step() {
        let first = ChunkKey {
            tensor_idx: 0,
            base_byte_offset: 0,
            rows: 1,
            row_bytes: 16,
            row_stride_bytes: 16,
            inner_step_byte_stride: 32,
        };
        let second = ChunkKey {
            base_byte_offset: 16,
            inner_step_byte_stride: 64,
            ..first
        };
        // Both loads cover sector 0 at step 0. Different strides separate
        // them on step 1, although their logical byte sizes are unchanged.
        assert_eq!(stage_bytes(&[first, second], 0, 32), 32);
        assert_eq!(stage_bytes(&[first, second], 1, 32), 64);
        assert_eq!(fitting_steps(&[first, second], 0..3, 32, 32.0), vec![0..1]);
        let separate_tensor = ChunkKey {
            tensor_idx: 1,
            ..second
        };
        assert_eq!(stage_bytes(&[first, separate_tensor], 0, 32), 64);
    }
}
