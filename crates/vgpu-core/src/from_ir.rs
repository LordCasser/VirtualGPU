//! KernelIR v0.1 to the core's kernel description, and the KernelIR-backed
//! L2 model.

use crate::ir::{self, CachePolicy, KernelIR, Op, WarpGroupRole};
use crate::kernel::{Access, CvWorkspace, Kernel, Spill, SpillScope, Tile, TripCounts, Work};
use crate::l2::SpillTraffic;
use crate::l2::{L2InitState, L2Model, L2Options, L2Profile};
use crate::profile::Profile;
use crate::sim::{LoadTraffic, ModelError, SpillSplit, Traffic, L2};
use std::collections::HashMap;
use std::ops::Range;

fn unsupported(what: impl Into<String>) -> ModelError {
    ModelError::Unsupported(what.into())
}

fn work(ops: &[Op], mma_key: &mut Option<String>) -> Result<Work, ModelError> {
    let mut w = Work::default();
    for op in ops {
        match op {
            Op::GmemLoad(g) => w.loads.push(Access {
                op_id: g.op_id.clone(),
                nominal_bytes: g.nominal_bytes_per_cta as f64,
                width_bytes: f64::from(g.transfer_width_bytes),
            }),
            Op::GmemStore(g) => w.stores.push(Access {
                op_id: g.op_id.clone(),
                nominal_bytes: g.nominal_bytes_per_cta as f64,
                width_bytes: f64::from(g.transfer_width_bytes),
            }),
            Op::SmemLoad(s) | Op::SmemStore(s) => w.smem_bytes += s.bytes_per_cta as f64,
            Op::Mma(m) => {
                let key = m.profile_key();
                match mma_key {
                    Some(k) if *k != key => {
                        return Err(unsupported(format!(
                            "mixed MMA instructions: {k} and {key}"
                        )))
                    }
                    _ => *mma_key = Some(key),
                }
                let [mi, ni, ki] = m.inst_mnk.map(f64::from);
                w.mma_flops += 2.0 * mi * ni * ki * m.count as f64;
            }
            Op::Alu(a) => w.alu_insts_per_warp += a.count as f64,
            Op::Sfu(a) => w.sfu_insts_per_warp += a.count as f64,
            Op::Shfl(a) => w.shfl_insts_per_warp += a.count as f64,
            Op::Barrier(b) => w.barriers += b.count as f64,
        }
    }
    Ok(w)
}

fn u32_of(x: u64, what: &str) -> Result<u32, ModelError> {
    u32::try_from(x).map_err(|_| unsupported(format!("{what} out of range: {x}")))
}

pub fn kernel_from_ir(ir: &KernelIR) -> Result<Kernel, ModelError> {
    if let Some(f) = ir.unsupported_features.first() {
        return Err(unsupported(f.clone()));
    }
    if ir
        .launch
        .warp_groups
        .iter()
        .any(|g| g.role != WarpGroupRole::Unified)
    {
        return Err(unsupported("warp specialization"));
    }
    if ir.launch.cluster_shape != [1, 1, 1] {
        return Err(unsupported("thread block clusters"));
    }
    if ir.body.epilogue.overlaps_next_tile {
        return Err(unsupported("epilogue overlapping the next tile"));
    }
    let tiles_per_program = match &ir.body.outer_loop.trip_counts {
        ir::TripCounts::Uniform(n) => TripCounts::Uniform(u32_of(*n, "outer trip count")?),
        ir::TripCounts::PerItem(v) => TripCounts::PerProgram(
            v.iter()
                .map(|&n| u32_of(n, "outer trip count"))
                .collect::<Result<_, _>>()?,
        ),
    };

    let grid = u32_of(ir.total_ctas(), "grid size")?;
    let tiles_of = |p: u32| match &tiles_per_program {
        TripCounts::Uniform(n) => *n,
        TripCounts::PerProgram(v) => v[p as usize],
    };
    // Pipeline iterations, uniform or per tile (causal attention).
    let (iterations, tile_iterations) = match &ir.body.pipeline_loop.trip_counts {
        ir::TripCounts::Uniform(n) => (u32_of(*n, "pipeline trip count")?, None),
        ir::TripCounts::PerItem(_) => {
            let per_tile = (0..grid)
                .map(|p| {
                    (0..tiles_of(p))
                        .map(|t| {
                            let n = ir.inner_trip_count(p, t).ok_or_else(|| {
                                unsupported("pipeline trip count missing for a tile")
                            })?;
                            u32_of(n, "pipeline trip count")
                        })
                        .collect::<Result<Vec<_>, _>>()
                })
                .collect::<Result<Vec<_>, _>>()?;
            (0, Some(per_tile))
        }
    };
    let mut mma_key = None;
    let tile = Tile {
        prologue: work(&ir.body.prologue.ops, &mut mma_key)?,
        iterations,
        per_iteration: work(&ir.body.pipeline_loop.ops, &mut mma_key)?,
        prefetch_distance: ir.body.pipeline_loop.prefetch_distance,
        epilogue: work(&ir.body.epilogue.ops, &mut mma_key)?,
    };
    let r = &ir.resources;
    let scope = match r.spill_scope {
        ir::SpillScope::None => SpillScope::None,
        ir::SpillScope::PrologueEpilogue => SpillScope::Once,
        ir::SpillScope::InnerLoopConfirmed => SpillScope::PerIteration { assumed: false },
        ir::SpillScope::InnerLoopAssumed => SpillScope::PerIteration { assumed: true },
    };
    // Each iteration runs only one of the loops that share the spill code.
    let loops = match (scope, r.spill_loop_count) {
        (SpillScope::PerIteration { .. }, Some(n)) if n > 1 => f64::from(n),
        _ => 1.0,
    };
    let spill = Spill {
        bytes_per_thread: (r.spill_loads_bytes + r.spill_stores_bytes) as f64 / loops,
        load_bytes_per_thread: r.spill_loads_bytes as f64 / loops,
        stack_frame_bytes: r.stack_frame_bytes,
        scope,
    };
    let ascend_res = ir
        .resources
        .vendor_extensions
        .as_ref()
        .and_then(|ext| ext.ascend.as_ref());
    let cv_workspace = ascend_res
        .map(|a| CvWorkspace {
            bytes_per_core: a.workspace_bytes.unwrap_or(0),
            loop_bytes_per_iter: a.workspace_loop_bytes.unwrap_or(0),
            overlap: a.workspace_multibuffer.unwrap_or(0) >= 2,
            sync_hops_per_iter: a.cv_sync_hops_per_iter.unwrap_or(0),
        })
        .unwrap_or_default();
    Ok(Kernel {
        grid,
        num_warps: ir.launch.num_warps,
        registers_per_thread: ir.resources.registers_per_thread,
        smem_per_cta_bytes: ir.total_smem_bytes(),
        ub_bytes: ascend_res.and_then(|a| a.ub_bytes).unwrap_or(0),
        l0c_bytes: ascend_res.and_then(|a| a.l0c_bytes).unwrap_or(0),
        cv_workspace,
        tiles_per_program,
        mma_key: mma_key.ok_or_else(|| unsupported("kernel without MMA"))?,
        tile,
        spill,
        async_loads: ir.body.pipeline_loop.async_copy != ir::AsyncCopyKind::None,
        tile_iterations,
    })
}

/// The L2 reuse model behind the core's `L2` interface.
pub struct IrL2<'a> {
    model: L2Model<'a>,
    policy: HashMap<String, CachePolicy>,
    capacity_peak: Option<u64>,
}

impl<'a> IrL2<'a> {
    pub fn new(ir: &'a KernelIR, p: &Profile, initial: L2InitState, options: L2Options) -> Self {
        let tensor_policy: HashMap<&str, CachePolicy> = ir
            .tensors
            .iter()
            .map(|t| (t.id.as_str(), t.cache_policy))
            .collect();
        let b = &ir.body;
        let policy = b
            .prologue
            .ops
            .iter()
            .chain(&b.pipeline_loop.ops)
            .chain(&b.epilogue.ops)
            .filter_map(|op| match op {
                Op::GmemLoad(g) | Op::GmemStore(g) => Some((
                    g.op_id.clone(),
                    tensor_policy
                        .get(g.tensor_id.as_str())
                        .copied()
                        .unwrap_or(CachePolicy::Default),
                )),
                _ => None,
            })
            .collect();
        IrL2 {
            model: L2Model::new(ir, L2Profile::from(p), initial, options),
            policy,
            capacity_peak: None,
        }
    }

    #[cfg_attr(not(any(feature = "python", test)), allow(dead_code))]
    pub(crate) fn geometry_supported(ir: &KernelIR) -> bool {
        ir.access_map.values().all(|entry| {
            matches!(
                entry,
                ir::AccessEntry::Strided2dPerOuterTile {
                    sidecar_ref: None,
                    ..
                }
            )
        })
    }

    #[cfg_attr(not(any(feature = "python", test)), allow(dead_code))]
    pub(crate) fn track_geometry(&mut self) {
        self.capacity_peak = Some(self.model.capacity_working_set_bytes());
    }

    #[cfg_attr(not(any(feature = "python", test)), allow(dead_code))]
    pub(crate) fn geometry_bytes(&self) -> Option<(u64, u64)> {
        self.capacity_peak
            .map(|peak| (peak, self.model.total_read_footprint_bytes()))
    }

    fn update_geometry(&mut self) {
        if let Some(peak) = &mut self.capacity_peak {
            *peak = (*peak).max(self.model.capacity_working_set_bytes());
        }
    }

    fn cache_policy(&self, access: &Access) -> CachePolicy {
        self.policy
            .get(&access.op_id)
            .copied()
            .unwrap_or(CachePolicy::Default)
    }
}

impl L2 for IrL2<'_> {
    fn set_carveout(&mut self, carveout_bytes: u64) {
        self.model.set_carveout(carveout_bytes);
    }

    fn begin_tile(&mut self, sm: u32, program: u32, tile: u32, t_ns: f64) {
        self.model.begin_tile(sm, program, tile, t_ns);
        self.update_geometry();
    }

    fn end_tile(&mut self, sm: u32, program: u32, tile: u32, t_ns: f64) {
        self.model.end_tile(sm, program, tile, t_ns);
    }

    fn split(
        &mut self,
        sm: u32,
        program: u32,
        tile: u32,
        a: &Access,
        k0: u32,
        k1: u32,
        is_write: bool,
        t_ns: f64,
    ) -> Traffic {
        let policy = self.cache_policy(a);
        let r = self.model.split(
            sm,
            program,
            tile,
            &a.op_id,
            k0.into(),
            k1.into(),
            is_write,
            policy,
            t_ns,
        );
        Traffic {
            resident: r.resident_hit_bytes,
            merged: r.merged_bytes,
            dram: r.dram_bytes,
        }
    }

    fn main_load(
        &mut self,
        _sm: u32,
        program: u32,
        tile: u32,
        access: &Access,
        steps: Range<u32>,
        _t_ns: f64,
    ) -> LoadTraffic {
        let policy = self.cache_policy(access);
        let (r, request) = self.model.split_main(
            program,
            tile,
            &access.op_id,
            steps.start.into()..steps.end.into(),
            policy,
        );
        let traffic = Traffic {
            resident: r.resident_hit_bytes,
            merged: r.merged_bytes,
            dram: r.dram_bytes,
        };
        LoadTraffic {
            traffic,
            request: request.unwrap_or(traffic),
        }
    }

    fn spill(
        &mut self,
        sm: u32,
        active_threads_in_sm: u32,
        carveout_bytes: u64,
        s: &Spill,
    ) -> SpillSplit {
        let bytes = s.bytes_per_thread.round() as u64;
        let SpillTraffic {
            l1_bytes_per_iter,
            l2_bytes_per_iter,
            dram_bytes_per_iter,
            overflow_ratio,
        } = self.model.account_spill(
            sm,
            active_threads_in_sm,
            carveout_bytes,
            s.stack_frame_bytes,
            bytes,
            0,
        );
        self.update_geometry();
        SpillSplit {
            l1: l1_bytes_per_iter as f64,
            l2: l2_bytes_per_iter as f64,
            dram: dram_bytes_per_iter as f64,
            miss: overflow_ratio,
        }
    }
}

#[cfg(test)]
mod geometry_tests {
    use super::*;
    use crate::ir::{AccessEntry, Strided2dEntry};
    use crate::sim::{simulate, Machine};

    fn inputs() -> (KernelIR, Profile) {
        (
            KernelIR::from_json_str(include_str!("../../../schemas/examples/gemm_sm89.json"))
                .unwrap(),
            Profile::from_json(include_str!("../../../profiles/rtx4070.json")).unwrap(),
        )
    }

    fn one_read(ir: &mut KernelIR, entries: Vec<Strided2dEntry>) {
        ir.launch.grid = [entries.len() as u32, 1, 1];
        ir.body.pipeline_loop.ops.retain(|op| match op {
            Op::GmemLoad(load) => load.access_ref == "acc_A",
            _ => true,
        });
        ir.access_map.insert(
            "acc_A".to_string(),
            AccessEntry::Strided2dPerOuterTile {
                sidecar_ref: None,
                entries,
            },
        );
    }

    #[test]
    fn exact_geometry_bytes_at_band_edges() {
        let (mut ir, mut p) = inputs();
        p.specs.l2_sector_bytes = 1;
        for endpoint in [18 * 1024 * 1024, 30 * 1024 * 1024] {
            for bytes in [endpoint - 1, endpoint, endpoint + 1] {
                one_read(
                    &mut ir,
                    vec![Strided2dEntry(0, 0, 0, 1, bytes, bytes, 0, false)],
                );
                let mut l2 = IrL2::new(&ir, &p, L2InitState::Warm, L2Options::default());
                assert_eq!(l2.geometry_bytes(), None);
                l2.track_geometry();
                assert_eq!(l2.geometry_bytes(), Some((0, bytes)));
                l2.begin_tile(0, 0, 0, 0.0);
                assert_eq!(l2.model.capacity_working_set_bytes(), bytes);
                assert_eq!(l2.geometry_bytes(), Some((bytes, bytes)));
            }
        }
    }

    #[test]
    fn explicit_blocks_are_uncomputable_for_geometry() {
        let (mut ir, _) = inputs();
        assert!(IrL2::geometry_supported(&ir));
        ir.access_map.insert(
            "acc_A".to_string(),
            AccessEntry::ExplicitBlocks {
                sidecar_ref: None,
                entries: vec![],
            },
        );
        assert!(!IrL2::geometry_supported(&ir));
    }

    #[test]
    fn geometry_peak_follows_active_chunks_and_persistent_spill() {
        let (mut ir, p) = inputs();
        let first = Strided2dEntry(0, 0, 0, 1, 64, 64, 0, false);
        let overlap = Strided2dEntry(0, 0, 32, 1, 64, 64, 0, false);
        one_read(&mut ir, vec![first, first, overlap]);
        for state in [L2InitState::Cold, L2InitState::Warm] {
            let mut l2 = IrL2::new(&ir, &p, state, L2Options::default());
            l2.track_geometry();
            let mut expected = 0;
            for (program, bytes) in [(0, 64), (1, 64), (2, 128)] {
                l2.begin_tile(program, program, 0, 0.0);
                assert_eq!(l2.model.capacity_working_set_bytes(), bytes);
                expected = expected.max(bytes);
                assert_eq!(l2.geometry_bytes(), Some((expected, 128)));
            }
            for program in [0, 1, 2] {
                l2.end_tile(program, program, 0, 1.0);
                assert_eq!(l2.geometry_bytes(), Some((128, 128)));
            }
            assert_eq!(l2.model.capacity_working_set_bytes(), 0);
            l2.begin_tile(0, 0, 0, 2.0);
            assert_eq!(l2.model.capacity_working_set_bytes(), 64);
            let spill = Spill {
                stack_frame_bytes: 16 * 1024,
                bytes_per_thread: 4.0,
                ..Spill::default()
            };
            l2.spill(0, 1024, 0, &spill);
            let with_spill = l2.model.capacity_working_set_bytes();
            assert!(with_spill > 128);
            assert_eq!(l2.geometry_bytes(), Some((with_spill, 128)));
            l2.end_tile(0, 0, 0, 3.0);
            assert_eq!(l2.model.capacity_working_set_bytes(), with_spill - 64);
            assert_eq!(l2.geometry_bytes(), Some((with_spill, 128)));
        }
    }

    #[test]
    fn recording_geometry_does_not_change_the_simulation() {
        let (ir, p) = inputs();
        let kernel = kernel_from_ir(&ir).unwrap();
        let machine = Machine::nominal(&p, &kernel.mma_key).unwrap();
        for state in [L2InitState::Cold, L2InitState::Warm] {
            let mut plain = IrL2::new(&ir, &p, state, L2Options::default());
            let mut diagnostic = IrL2::new(&ir, &p, state, L2Options::default());
            diagnostic.track_geometry();
            let expected = simulate(&kernel, &p, &machine, &mut plain).unwrap();
            let tracked = simulate(&kernel, &p, &machine, &mut diagnostic).unwrap();
            assert_eq!(expected, tracked);
            assert_eq!(plain.geometry_bytes(), None);
            let (w1, w2) = diagnostic.geometry_bytes().unwrap();
            assert!(w1 > 0 && w2 > 0);
            assert_eq!(diagnostic.model.active_working_set_bytes(), 0);
        }
    }

    #[test]
    fn total_read_geometry_covers_all_outer_tiles_and_inner_steps() {
        let (mut ir, p) = inputs();
        let stepped = Strided2dEntry(0, 0, 0, 1, 64, 64, 32, false);
        let invariant = Strided2dEntry(0, 0, 32, 1, 64, 64, 0, false);
        one_read(&mut ir, vec![stepped, invariant, stepped, invariant]);
        ir.launch.grid = [2, 1, 1];
        ir.body.outer_loop.trip_counts = ir::TripCounts::Uniform(2);
        ir.body.pipeline_loop.trip_count_mode = ir::InnerTripCountMode::Uniform;
        ir.body.pipeline_loop.trip_counts = ir::TripCounts::Uniform(3);
        let mut l2 = IrL2::new(&ir, &p, L2InitState::Cold, L2Options::default());
        l2.track_geometry();
        assert_eq!(l2.geometry_bytes(), Some((0, 256)));
        l2.begin_tile(0, 0, 0, 0.0);
        l2.begin_tile(1, 1, 0, 0.0);
        assert_eq!(l2.model.capacity_working_set_bytes(), 64);
        l2.end_tile(0, 0, 0, 1.0);
        l2.begin_tile(0, 0, 1, 1.0);
        assert_eq!(l2.model.capacity_working_set_bytes(), 128);
        assert_eq!(l2.geometry_bytes(), Some((128, 256)));
    }
}
