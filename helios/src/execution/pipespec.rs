/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Production Continuous w=1 PipeSpec wave controller for PP=2/3/4 ranks.
//!
//! Coordinates persistent in-flight single-token waves across `world_size` pipeline stages
//! using a single `speculative1x1` graph per rank, a 128-byte MappedHost `pipe_ctrl`
//! mailbox per rank, and a 32-byte MappedHost `pipe_outcome` reply on Rank 0.

use std::collections::HashMap;
use std::mem::size_of;

use super::manifest::{ExecutionManifest, GraphKind, REQUEST_LANES};
use super::transport::{FrameCompletion, Upload};

pub(crate) const PIPE_CTRL_WORDS: usize = 16;
pub(crate) const PIPE_CTRL_BYTES: usize = PIPE_CTRL_WORDS * size_of::<i64>();
const PIPE_DRAFT_SLOTS: i64 = 4;
const PAGE_TOKENS: i64 = 128;

#[derive(Clone, Copy, Debug)]
struct PipeWave {
    pos: i64,
    in_slot: i64,    // -2 = copy from state_pool[req_state_row], >=0 = copy from ring[in_slot]
    out_slot: i64,   // 0..ring_slots-1
    draft_idx: i64,  // draft slot index that produced this wave's input token (-1 if committed)
}

#[derive(Clone, Copy, Debug)]
struct PendingCommit {
    slot: usize,
    generation: i64,
    next_on_rank: [Option<PipeWave>; 16],
    next_pos: i64,
    next_in_slot: i64,
    next_ring_cursor: i64,
    next_draft_cursor: i64,
    next_launch_idx: i64,
    has_next_launch: bool,
    verified_pos: i64,
}

pub(crate) struct PipeSpecController {
    world_size: usize,
    graph_index: usize,
    ring_slots: i64,
    scratch_slot: i64,
    /// Per-slot `(generation, consumed_tokens)` updated on every `poll()` completion.
    slot_consumed: [(i64, i64); REQUEST_LANES],
    /// Resident mirror of delta-uploaded input buffers (`live_rows`, `row_slot_ids`, `row_generations`, `page_tables`, `draft_page_tables`).
    cached_inputs: HashMap<String, Vec<u8>>,
    /// Current active PipeSpec stream owner `(slot, generation)`.
    owner: Option<(usize, i64)>,
    /// Waves queued at each rank's input (`1..world_size`; index 0 unused).
    on_rank: [Option<PipeWave>; 16],
    /// Position of the next wave to launch on Rank 0.
    next_pos: i64,
    /// Ring slot holding state preceding `next_pos` (`-2` = read from `state_pool[req_state_row]`).
    next_in_slot: i64,
    ring_cursor: i64,
    draft_cursor: i64,
    last_draft_idx: i64,
    has_pending_absorb: bool,
    /// Expected `consumed_tokens` of the oldest wave currently at Rank `world_size - 1`.
    expected_pos: i64,
    /// In-flight commit tick awaiting `poll()` + `pipe_outcome` readback.
    pending_commit: Option<PendingCommit>,
    /// Telemetry counters.
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) fill_ticks: u64,
}

impl PipeSpecController {
    /// Detect whether this manifest exports PipeSpec (`pipe_ctrl` + `pipe_outcome` + `speculative1x1`).
    pub(crate) fn detect(manifest: &ExecutionManifest, world_size: usize) -> Option<Self> {
        if !(2..=16).contains(&world_size) {
            return None;
        }
        let ctrl = manifest.buffer("pipe_ctrl").ok()?;
        let outcome = manifest.buffer("pipe_outcome").ok()?;
        if ctrl.nbytes < PIPE_CTRL_BYTES || outcome.nbytes < 4 * size_of::<i64>() {
            return None;
        }
        let graph_index = manifest.graphs.iter().position(|g| {
            g.kind == GraphKind::Speculative
                && g.batch_capacity == 1
                && g.token_capacity == 1
        })?;
        let ring_slots = (world_size + 1) as i64;
        let mut cached_inputs = HashMap::new();
        for name in [
            "live_rows",
            "row_slot_ids",
            "row_generations",
            "page_tables",
            "draft_page_tables",
        ] {
            if let Ok(buf) = manifest.buffer(name) {
                let fill = if name.contains("page_tables") { 0xFFu8 } else { 0u8 };
                cached_inputs.insert(name.to_owned(), vec![fill; buf.nbytes]);
            }
        }
        Some(Self {
            world_size,
            graph_index,
            ring_slots,
            scratch_slot: ring_slots,
            slot_consumed: [(-1, 0); REQUEST_LANES],
            cached_inputs,
            owner: None,
            on_rank: [None; 16],
            next_pos: 0,
            next_in_slot: -2,
            ring_cursor: 0,
            draft_cursor: 0,
            last_draft_idx: 0,
            has_pending_absorb: false,
            expected_pos: -1,
            pending_commit: None,
            hits: 0,
            misses: 0,
            fill_ticks: 0,
        })
    }

    pub(crate) fn is_pipespec_graph(&self, graph_index: usize) -> bool {
        graph_index == self.graph_index
    }

    pub(crate) fn reset(&mut self) {
        self.owner = None;
        self.on_rank = [None; 16];
        self.next_pos = 0;
        self.next_in_slot = -2;
        self.ring_cursor = 0;
        self.draft_cursor = 0;
        self.last_draft_idx = 0;
        self.has_pending_absorb = false;
        self.expected_pos = -1;
        self.pending_commit = None;
    }

    /// Mirror partial/delta uploads into the resident input cache before every submission.
    pub(crate) fn observe_uploads(&mut self, uploads: &[Upload<'_>]) {
        for u in uploads {
            if let Some(buf) = self.cached_inputs.get_mut(u.buffer) {
                let end = u.offset.saturating_add(u.bytes.len());
                if end <= buf.len() {
                    buf[u.offset..end].copy_from_slice(u.bytes);
                }
            }
        }
    }

    fn read_cached_i32(&self, name: &str, elem_idx: usize) -> Option<i32> {
        let buf = self.cached_inputs.get(name)?;
        let off = elem_idx.checked_mul(size_of::<i32>())?;
        let slice = buf.get(off..off + 4)?;
        Some(i32::from_ne_bytes(slice.try_into().ok()?))
    }

    fn read_cached_i64(&self, name: &str, elem_idx: usize) -> Option<i64> {
        let buf = self.cached_inputs.get(name)?;
        let off = elem_idx.checked_mul(size_of::<i64>())?;
        let slice = buf.get(off..off + 8)?;
        Some(i64::from_ne_bytes(slice.try_into().ok()?))
    }

    fn read_slot_id(&self, manifest: &ExecutionManifest) -> Option<usize> {
        let buf = manifest.buffer("row_slot_ids").ok()?;
        let val = if buf.dtype.size() == 8 {
            self.read_cached_i64("row_slot_ids", 0)?
        } else {
            self.read_cached_i32("row_slot_ids", 0)? as i64
        };
        usize::try_from(val).ok().filter(|&s| s < REQUEST_LANES)
    }

    fn read_live_rows(&self, manifest: &ExecutionManifest) -> i64 {
        let Ok(buf) = manifest.buffer("live_rows") else {
            return 0;
        };
        if buf.dtype.size() == 8 {
            self.read_cached_i64("live_rows", 0).unwrap_or(0)
        } else {
            self.read_cached_i32("live_rows", 0).unwrap_or(0) as i64
        }
    }

    fn page_allocated(
        &self,
        manifest: &ExecutionManifest,
        table_name: &str,
        slot: usize,
        pos: i64,
    ) -> bool {
        if pos < 0 {
            return false;
        }
        let Ok(buf) = manifest.buffer(table_name) else {
            return false;
        };
        if buf.shape.len() != 2 {
            return false;
        }
        let cols = buf.shape[1];
        let col = (pos / PAGE_TOKENS) as usize;
        if col >= cols {
            return false;
        }
        let idx = slot * cols + col;
        let page = if buf.dtype.size() == 8 {
            self.read_cached_i64(table_name, idx).unwrap_or(-1)
        } else {
            self.read_cached_i32(table_name, idx).unwrap_or(-1) as i64
        };
        page >= 0
    }

    /// Build `(fill_ticks, commit_tick)` per-rank `pipe_ctrl` arrays for this `speculative1x1` submission.
    ///
    /// - Steady-state HIT: `fill_ticks` is empty (0 fill ticks!) and `commit_tick` advances all `P` ranks in 1 tick.
    /// - Cold start / post-miss: `fill_ticks` has `P - 1` ticks to fill the pipeline, followed by `commit_tick`.
    pub(crate) fn plan_round(
        &mut self,
        uploads: &[Upload<'_>],
        manifest: &ExecutionManifest,
    ) -> (Vec<Vec<[i64; PIPE_CTRL_WORDS]>>, Vec<[i64; PIPE_CTRL_WORDS]>) {
        let p = self.world_size;
        self.observe_uploads(uploads);
        let live_rows = self.read_live_rows(manifest);
        let slot = self.read_slot_id(manifest);
        let req_gen = self.read_cached_i64("row_generations", 0);

        let (Some(slot), Some(generation)) = (slot, req_gen) else {
            self.reset();
            return (Vec::new(), self.idle_ctrls());
        };
        if live_rows != 1 {
            self.reset();
            return (Vec::new(), self.idle_ctrls());
        }

        let (tracked_gen, cur_pos) = self.slot_consumed[slot];
        if tracked_gen != generation || cur_pos < 0 {
            self.reset();
            return (Vec::new(), self.idle_ctrls());
        }

        // Check if pipeline is hot and aligned with `(slot, generation, cur_pos)`
        let hot = self.owner == Some((slot, generation))
            && self.on_rank[p - 1].is_some_and(|w| w.pos == cur_pos)
            && self.expected_pos == cur_pos;

        let mut fill_ticks: Vec<Vec<[i64; PIPE_CTRL_WORDS]>> = Vec::new();
        if !hot {
            self.reset();
            self.owner = Some((slot, generation));
            self.next_pos = cur_pos;
            self.next_in_slot = -2;
            self.ring_cursor = 0;
            self.draft_cursor = 0;
            self.last_draft_idx = -1;
            self.has_pending_absorb = false;
            self.expected_pos = cur_pos;

            // Execute P - 1 fill ticks so Wave(cur_pos) reaches Rank P - 1!
            for fill_i in 0..(p - 1) {
                let use_pending = fill_i == 0;
                let ctrls = self.step_tick(
                    slot,
                    uploads,
                    manifest,
                    use_pending,
                    false, // do_verify = false on fill ticks!
                );
                fill_ticks.push(ctrls);
                self.fill_ticks += 1;
            }
        }

        // Build the commit tick (Wave(cur_pos) is now on Rank P - 1!)
        let commit_ctrls = self.step_tick(
            slot,
            uploads,
            manifest,
            false, // use_pending = false (unless P==1, impossible here)
            true,  // do_verify = true!
        );

        (fill_ticks, commit_ctrls)
    }

    fn idle_ctrls(&self) -> Vec<[i64; PIPE_CTRL_WORDS]> {
        let mut out = vec![[0i64; PIPE_CTRL_WORDS]; self.world_size];
        for c in &mut out {
            c[1] = -1; // wave_pos = -1
            c[2] = -1; // in_ring_row = -1
            c[3] = self.scratch_slot;
            c[6] = -1; // commit_ring_row = -1
            c[15] = -1;
        }
        out
    }

    fn step_tick(
        &mut self,
        slot: usize,
        _uploads: &[Upload<'_>],
        manifest: &ExecutionManifest,
        use_pending: bool,
        do_verify: bool,
    ) -> Vec<[i64; PIPE_CTRL_WORDS]> {
        let p = self.world_size;
        let mut ctrls = self.idle_ctrls();

        // Decide whether Rank 0 can launch a new wave `w0` at `self.next_pos`
        let can_launch_page = self.page_allocated(manifest, "page_tables", slot, self.next_pos);
        let can_launch_tok = use_pending || self.last_draft_idx >= 0;
        let w0: Option<PipeWave> = if can_launch_page && can_launch_tok {
            let out_s = self.ring_cursor;
            let in_s = self.next_in_slot;
            let launch_didx = if use_pending { -1 } else { self.last_draft_idx };
            let wave = PipeWave {
                pos: self.next_pos,
                in_slot: in_s,
                out_slot: out_s,
                draft_idx: launch_didx,
            };
            Some(wave)
        } else {
            None
        };

        // Decide whether Rank 0 should run blk.40 1-step draft during slack (for next_pos + 1)
        let draft_pos_ok = w0.is_some_and(|w| {
            w.pos >= 1
                && self.page_allocated(manifest, "draft_page_tables", slot, w.pos - 1)
                && self.page_allocated(manifest, "page_tables", slot, w.pos + 1)
        });
        let r0_do_draft = w0.is_some() && draft_pos_ok;
        let r0_draft_idx = self.draft_cursor;

        // Wave finishing on Rank P - 1 (only present on commit tick!)
        let finished_w = self.on_rank[p - 1];
        let commit_ring_slot = if do_verify {
            finished_w.map_or(-1, |w| w.out_slot)
        } else {
            -1
        };

        // Compute post-tick wave positions `new_on_rank`
        let mut new_on_rank = [None; 16];
        for r in (2..p).rev() {
            new_on_rank[r] = self.on_rank[r - 1];
        }
        new_on_rank[1] = w0;

        // Wave that will be verified against `finished_w`'s target logits: `new_on_rank[p - 1]`!
        let verify_wave = if do_verify { new_on_rank[p - 1] } else { None };
        let has_next_wave = verify_wave.is_some_and(|w| w.draft_idx >= 0);
        let verify_idx = verify_wave.map_or(0, |w| w.draft_idx.max(0));

        // Populate Rank 0 ctrl
        let c0 = &mut ctrls[0];
        if let Some(w) = w0 {
            c0[0] = 1;
            c0[1] = w.pos;
            c0[2] = w.in_slot;
            c0[3] = w.out_slot;
            c0[4] = 1; // do_send -> R1
        }
        c0[5] = if finished_w.is_some() { 1 } else { 0 }; // do_recv <- R_{P-1}
        c0[6] = commit_ring_slot;
        c0[7] = if use_pending { 1 } else { 0 };
        c0[8] = if r0_do_draft { 1 } else { 0 };
        c0[9] = if self.has_pending_absorb { 1 } else { 0 };
        c0[10] = if do_verify { 1 } else { 0 };
        c0[11] = if has_next_wave { 1 } else { 0 };
        c0[12] = verify_idx;
        c0[13] = r0_draft_idx;
        c0[14] = if use_pending { 0 } else { self.last_draft_idx.max(0) };
        c0[15] = finished_w.map_or(-1, |w| w.pos);

        // Populate Peer ranks 1..P-1 ctrl
        for r in 1..p {
            let cr = &mut ctrls[r];
            let prev_sends = if r == 1 {
                w0.is_some()
            } else {
                self.on_rank[r - 1].is_some()
            };
            if let Some(w) = self.on_rank[r] {
                cr[0] = 1;
                cr[1] = w.pos;
                cr[2] = w.in_slot;
                cr[3] = w.out_slot;
                cr[4] = 1; // do_send -> (r + 1) % P
            }
            cr[5] = if prev_sends { 1 } else { 0 }; // do_recv <- (r - 1) % P
            cr[6] = commit_ring_slot;
        }

        // Advance cursor state
        let (next_pos, next_in_slot, next_ring_cursor) = if let Some(w) = w0 {
            (w.pos + 1, w.out_slot, (w.out_slot + 1) % self.ring_slots)
        } else {
            (self.next_pos, self.next_in_slot, self.ring_cursor)
        };
        let (next_draft_cursor, next_last_draft_idx) = if r0_do_draft {
            ((self.draft_cursor + 1) % PIPE_DRAFT_SLOTS, r0_draft_idx)
        } else {
            (self.draft_cursor, -1)
        };

        if do_verify {
            // Defer state advance until `on_completion` reads `pipe_outcome.hit_flag`!
            let (owner_slot, owner_gen) = self.owner.unwrap_or((slot, -1));
            self.pending_commit = Some(PendingCommit {
                slot: owner_slot,
                generation: owner_gen,
                next_on_rank: new_on_rank,
                next_pos,
                next_in_slot,
                next_ring_cursor,
                next_draft_cursor,
                next_launch_idx: next_last_draft_idx,
                has_next_launch: next_last_draft_idx >= 0,
                verified_pos: finished_w.map_or(-1, |w| w.pos),
            });
        } else {
            // Fill tick advances immediately (no verification on fill ticks)
            self.on_rank = new_on_rank;
            self.next_pos = next_pos;
            self.next_in_slot = next_in_slot;
            self.ring_cursor = next_ring_cursor;
            self.draft_cursor = next_draft_cursor;
            self.last_draft_idx = next_last_draft_idx;
            self.has_pending_absorb = false;
        }

        ctrls
    }

    /// Observe every completed frame to keep `slot_consumed` current and commit/flush PipeSpec waves.
    pub(crate) fn on_completion(
        &mut self,
        completion: &FrameCompletion,
        pipe_outcome: Option<[i64; 4]>,
    ) {
        // Update per-slot consumed_tokens from EVERY completed frame (Prefill, Restore, Decode, Speculative!)
        for (slot, rec) in completion.records.iter().enumerate() {
            if slot < REQUEST_LANES && rec.status != 0 {
                if rec.status == 1 {
                    self.slot_consumed[slot] = (rec.generation, rec.consumed_tokens);
                } else {
                    // FINISHED or ERROR -> invalidate
                    self.slot_consumed[slot] = (-1, 0);
                }
            }
        }

        if completion.graph_index != self.graph_index {
            // Any non-PipeSpec completion invalidates in-flight waves (state already synced).
            if self.owner.is_some() {
                self.reset();
            }
            return;
        }

        let Some(pending) = self.pending_commit.take() else {
            return;
        };
        let Some(outcome) = pipe_outcome else {
            self.reset();
            return;
        };

        let hit_flag = outcome[0];
        let status = outcome[1];
        let consumed_after = outcome[3];

        if status == 1 && pending.slot < REQUEST_LANES {
            self.slot_consumed[pending.slot] = (pending.generation, consumed_after);
        }

        if hit_flag != 0 && status == 1 {
            // SPECULATIVE HIT! Keep the P - 1 waves in flight for the next tick!
            self.hits += 1;
            self.owner = Some((pending.slot, pending.generation));
            self.on_rank = pending.next_on_rank;
            self.next_pos = pending.next_pos;
            self.next_in_slot = pending.next_in_slot;
            self.ring_cursor = pending.next_ring_cursor;
            self.draft_cursor = pending.next_draft_cursor;
            self.last_draft_idx = if pending.has_next_launch {
                pending.next_launch_idx
            } else {
                -1
            };
            self.has_pending_absorb = true;
            self.expected_pos = pending.verified_pos + 1;
        } else {
            // SPECULATIVE MISS or REQUEST FINISHED -> O(1) zero-copy flush!
            if status == 1 {
                self.misses += 1;
            }
            self.reset();
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::Fence;
    use crate::execution::manifest::{BufferDescriptor, Dtype, ExecutionManifest, GraphDescriptor, SamplingMode};
    use crate::execution::transport::{CompletionRecord, ExecutionTiming, FrameCompletion};

    fn pipespec_manifest() -> ExecutionManifest {
        let mut m = super::super::tests::manifest();
        m.max_active = 1;
        m.completion_token_capacity = 2;
        for (name, nbytes, dtype, shape, strides) in [
            ("pipe_ctrl", PIPE_CTRL_BYTES, Dtype::Int64, vec![16], vec![1]),
            ("pipe_outcome", 32, Dtype::Int64, vec![4], vec![1]),
            ("live_rows", 4, Dtype::Int32, vec![1], vec![1]),
            ("row_slot_ids", 4, Dtype::Int32, vec![1], vec![1]),
            ("row_generations", 8, Dtype::Int64, vec![1], vec![1]),
            ("page_tables", 16, Dtype::Int32, vec![1, 4], vec![4, 1]),
            ("draft_page_tables", 16, Dtype::Int32, vec![1, 4], vec![4, 1]),
        ] {
            if !m.buffers.iter().any(|b| b.name == name) {
                m.buffers.push(BufferDescriptor {
                    name: name.into(),
                    address: 0,
                    nbytes,
                    dtype,
                    shape,
                    strides,
                });
            }
        }
        m.graphs.push(GraphDescriptor {
            confidence_width: 0,
            draft_tokens: 0,
            name: "speculative1x1".into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            handle: 0,
            batch_capacity: 1,
            token_capacity: 1,
            packed_token_capacity: 1,
            prefill_capacity: 0,
            estimated_duration_ns: 1_000_000,
            input_bindings: vec![],
            tuned_bindings: vec![],
            output_bindings: vec![],
            grammar_delivery: false,
        });
        m
    }

    fn make_completion(graph_index: usize, req_gen: i64, consumed: i64, status: i64) -> FrameCompletion {
        FrameCompletion {
            fence: Fence(1),
            graph_index,
            timing: ExecutionTiming::default(),
            records: vec![CompletionRecord {
                generation: req_gen,
                submission_sequence: 1,
                consumed_tokens: consumed,
                generated_tokens: 1,
                token_id: 42,
                status,
                error_code: 0,
                reserved: 0,
                vector: None,
            }].into(),
            logprobs: None,
            prompt_logprobs: None,
            proposal_confidence: None,
            speculative_survival: None,
            outputs: vec![],
            video_outputs: vec![],
        }
    }

    #[test]
    fn pipespec_delta_uploads_hits_and_miss_rollback() {
        let m = pipespec_manifest();
        let mut ctrl = PipeSpecController::detect(&m, 3).expect("detect pp3");
        let spec_idx = ctrl.graph_index;
        ctrl.on_completion(&make_completion(99, 1, 40, 1), None);

        let live = 1i32.to_ne_bytes();
        let slot0 = 0i32.to_ne_bytes();
        let gen1 = 1i64.to_ne_bytes();
        let pages: Vec<u8> = [0i32, -1, -1, -1].iter().flat_map(|v| v.to_ne_bytes()).collect();
        let init_uploads = vec![
            Upload { buffer: "live_rows", offset: 0, bytes: &live },
            Upload { buffer: "row_slot_ids", offset: 0, bytes: &slot0 },
            Upload { buffer: "row_generations", offset: 0, bytes: &gen1 },
            Upload { buffer: "page_tables", offset: 0, bytes: &pages },
            Upload { buffer: "draft_page_tables", offset: 0, bytes: &pages },
        ];

        // 1. Cold start -> 2 fill ticks + 1 commit tick
        let (fills, commit) = ctrl.plan_round(&init_uploads, &m);
        assert_eq!(fills.len(), 2);
        assert_eq!(fills[0][0][7], 1);
        assert_eq!(fills[0][0][10], 0);
        assert_eq!(commit[0][10], 1);
        assert_eq!(commit[0][15], 40);

        // 2. HIT -> next round has 0 fill ticks even with EMPTY delta uploads
        ctrl.on_completion(&make_completion(spec_idx, 1, 41, 1), Some([1, 1, 99, 41]));
        let (fills2, commit2) = ctrl.plan_round(&[], &m);
        assert!(fills2.is_empty(), "steady-state hit must need 0 fill ticks");
        assert_eq!(commit2[0][10], 1);
        assert_eq!(commit2[0][15], 41);

        // 3. MISS -> O(1) rollback, next round runs 2 fill ticks from pos 42
        ctrl.on_completion(&make_completion(spec_idx, 1, 42, 1), Some([0, 1, 100, 42]));
        let (fills3, commit3) = ctrl.plan_round(&[], &m);
        assert_eq!(fills3.len(), 2);
        assert_eq!(commit3[0][15], 42);
    }
}
