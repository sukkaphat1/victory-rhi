    use super::{completion_confirmed, flagged_pieces, landable};

    #[test]
    fn cpu_native_stream56_recording_holds_source_through_texture_epoch_and_abandonment() {
        use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
        use crate::resource::{self, NativeRange, NativeTitleFree};
        for abandoned in [false, true] {
            let (cpu, primary, mapping) = resource::test_native_recording_buffer();
            let mut recording = super::Deferred::default();
            // This is the same range pin used by deferred ordinary and
            // strict prelude texture staging. The mapping cannot be reused
            // while their source remains in a recording.
            recording.hold_native_range(cpu + 16, 64);
            assert_eq!(recording.native_owners.len(), 1);
            recording.note_texture_prepared(56, 0);
            let stale = Arc::new(AtomicBool::new(false));
            let flag = stale.clone();
            let epoch = recording.note_texture_written_generation(56, super::TextureWrite::Whole);
            recording.defer_after_texture_write(epoch, move |_| flag.store(true, Ordering::Release));
            // Native buffer writes use this B54 epoch invalidation API.
            recording.title_written_range(Some((cpu + 16, 64)));
            assert!(!recording.texture_prepared(56, 0));
            assert!(!recording.texture_written(56));
            assert_eq!(recording.native_owners.len(), 1);

            let current = Arc::new(AtomicBool::new(false));
            let flag = current.clone();
            let epoch = recording.note_texture_written_generation(56, super::TextureWrite::Subresource(0));
            recording.defer_after_texture_write(epoch, move |_| flag.store(true, Ordering::Release));

            let destruction = resource::native_title_destruction(primary as usize, cpu, 2).unwrap();
            assert_eq!(resource::resource_release(primary), 0);
            assert_eq!(destruction.release(2, cpu), NativeTitleFree::Released);
            drop(destruction);
            crate::port::native_title_cpu_collect();
            assert!(matches!(resource::native_title_lease(cpu as u64, 1), NativeRange::Conflict));
            assert_ne!(mapping.strong_count(), 0);
            if !abandoned {
                for callback in recording.take_after_submit() {
                    callback(9);
                }
                assert!(current.load(Ordering::Acquire));
            }
            assert!(!stale.load(Ordering::Acquire));
            drop(recording);
            assert_eq!(current.load(Ordering::Acquire), !abandoned);
            crate::port::native_title_cpu_collect();
            if std::env::var("VICTORY_BURY_LAG").as_deref() == Ok("0") {
                assert_eq!(mapping.strong_count(), 0);
                assert!(matches!(resource::native_title_lease(cpu as u64, 1), NativeRange::Unknown));
            }
        }
    }

    #[test]
    fn cpu_cross_consumer_alias_barrier_is_once_per_native_serial_and_submission() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut planned = std::collections::HashSet::new();
        let non_pooled = AtomicBool::new(false);
        assert!(!super::plan_aliasing_barrier(false, &non_pooled, 10, &mut planned));
        assert!(!non_pooled.load(Ordering::Acquire));
        let first = AtomicBool::new(false);
        assert!(super::plan_aliasing_barrier(true, &first, 11, &mut planned));
        assert!(!super::plan_aliasing_barrier(true, &first, 11, &mut planned));
        assert!(!first.load(Ordering::Acquire), "assembly is not submission");
        let replacement = AtomicBool::new(false);
        assert!(super::plan_aliasing_barrier(true, &replacement, 12, &mut planned));
        // Discarded assembly leaves the barrier available. Only a successful
        // submission's callback sets the persistent bit.
        planned.clear();
        assert!(super::plan_aliasing_barrier(true, &first, 11, &mut planned));
        super::commit_aliasing_barrier(&first);
        planned.clear();
        assert!(!super::plan_aliasing_barrier(true, &first, 11, &mut planned));
        assert!(super::plan_aliasing_barrier(true, &replacement, 12, &mut planned));
    }

    #[test]
    fn cpu_cross_consumer_alias_pair_tracks_source_and_destination_serials() {
        let mut deferred = super::Deferred::default();
        assert!(deferred.first_alias_pair(11, 21));
        assert!(!deferred.first_alias_pair(11, 21));
        assert!(deferred.first_alias_pair(11, 22));
        assert!(deferred.first_alias_pair(12, 21));
        deferred.title_written_range(Some((usize::MAX - 0x1000, 0x100)));
        assert!(deferred.first_alias_pair(11, 21));
    }

    #[test]
    fn cpu_cross_consumer_recovery_refresh_precedes_prelude_finish_and_note_held() {
        let order = std::cell::RefCell::new(Vec::new());
        let copies = super::after_texture_refresh(
            || order.borrow_mut().push("Step::Texture refresh"),
            || {
                order.borrow_mut().push("PreludeUpload::finish_refresh / note_held");
                vec![17]
            },
        );
        assert_eq!(copies, vec![17]);
        assert_eq!(order.into_inner(), ["Step::Texture refresh", "PreludeUpload::finish_refresh / note_held"]);
    }

    #[test]
    fn cpu_b80_host_replays_recorded_and_appended_fallback_intents() {
        let mut recording = vec![11, 12];
        let mut cursor = 0;
        assert_eq!(super::recorded_since(&recording, &mut cursor), [11, 12]);
        recording.push(21);
        assert_eq!(super::recorded_since(&recording, &mut cursor), [21]);
        assert!(super::recorded_since(&recording, &mut cursor).is_empty());
        // The superseded sparse intent is removed only after traversal.
        recording.retain(|&serial| serial != 11);
        let mut next_execution = 0;
        assert_eq!(super::recorded_since(&recording, &mut next_execution), [12, 21]);
        assert_eq!(recording, [12, 21]);
    }

    #[test]
    fn cpu_b80_host_requires_owned_spans_and_no_duplicate_sparse_occurrence() {
        // An ordinary-only list, including one already rewritten on a
        // previous execution, cannot require a mid-group descriptor rewrite.
        assert_eq!(super::private_span_group([(1, false, false), (1, false, false)]), Some(false));
        assert_eq!(super::private_span_group([(1, true, false), (1, true, false)]), Some(true));
        assert_eq!(super::private_span_group([(1, true, true), (2, true, true)]), Some(true));
        assert_eq!(super::private_span_group([(1, true, true), (1, true, true)]), None);
        assert_eq!(super::private_span_group([(1, false, true)]), None);
        // Reexecution in a distinct submission is valid after settling.
        assert_eq!(super::private_span_group([(1, true, true)]), Some(true));
        assert_eq!(super::private_span_group([(1, true, true)]), Some(true));
    }

    #[test]
    fn cpu_b80_host_serial_occurrences_land_before_rewriting_same_recording() {
        // Both direct and detached execution use this decision and
        // occurrence runner. The second use of list 7 must see the write
        // from list 8, and must not mutate the first consumer's table
        // before that consumer has landed.
        assert!(!super::serial_recording_execution(false, [false, false]));
        assert!(super::serial_recording_execution(false, [true, false, true]));
        assert!(super::serial_recording_execution(true, [false, false]));
        let mut source = 17;
        let mut table = 17;
        let mut landed = 0;
        let mut events = Vec::new();
        let receipt = super::serial_occurrences([7, 8, 7], |list| {
            let fence = landed + 1;
            events.push((list, "prepare", fence, source));
            if list == 7 && table != source {
                assert_eq!(landed, 2);
                table = source;
            }
            if list == 7 {
                assert_eq!(table, source);
            } else {
                source = 21;
            }
            // The production callback waits for the real fence and CPU
            // copy-back before returning its own landing receipt.
            landed = fence;
            events.push((list, "land", fence, source));
            fence
        });
        assert_eq!(receipt, Some(3));
        assert_eq!(events, [
            (7, "prepare", 1, 17), (7, "land", 1, 17),
            (8, "prepare", 2, 17), (8, "land", 2, 21),
            (7, "prepare", 3, 21), (7, "land", 3, 21),
        ]);
        // A missing last receipt must never be replaced by an earlier one.
        assert_eq!(super::serial_occurrences([1, 2], |n|
            (n == 1).then_some(n)).flatten(), None);
    }

    #[test]
    fn cpu_b80_host_sparse_binding_requires_recordable_ordinary_state() {
        const SRV: u32 = 0xc0;
        const COPY_DEST: u32 = 0x400;
        assert!(super::sparse_fallback_binding_compatible(None, false, false));
        assert!(super::sparse_fallback_binding_compatible(Some((SRV, SRV)), false, false));
        assert!(!super::sparse_fallback_binding_compatible(Some((COPY_DEST, COPY_DEST)), false, false));
        assert!(!super::sparse_fallback_binding_compatible(Some((SRV, COPY_DEST)), true, false));
        assert!(!super::sparse_fallback_binding_compatible(Some((SRV, SRV)), true, false));
        assert!(!super::sparse_fallback_binding_compatible(Some((SRV, SRV)), false, true));
    }

    #[test]
    fn cpu_b87_deferred_srv_state_can_select_owner_only_at_prelude() {
        use super::{FALLBACK_SRV, LateReadState, late_read_state, install_late_read};
        use std::collections::HashMap;
        let mut states = HashMap::new();
        // No native state or native owner is recorded merely because a
        // sparse read reserves fallback. A later exact selected owner is
        // the only allocation that enters the submission state ledger.
        assert_eq!(late_read_state(None, false, false), Some(LateReadState::PreludeOnly));
        assert!(states.is_empty());
        assert!(install_late_read(&mut states, 22, "late ordinary", LateReadState::PreludeOnly));
        assert_eq!(states.get(&22), Some(&(FALLBACK_SRV, FALLBACK_SRV, "late ordinary")));
        assert!(!states.contains_key(&11));
        // Replay keeps the initial/final SRV metadata rather than
        // requiring a native command to be recorded a second time.
        assert_eq!(late_read_state(Some((FALLBACK_SRV, FALLBACK_SRV)), false, false),
            Some(LateReadState::Recorded));
        assert!(install_late_read(&mut states, 22, "late ordinary", LateReadState::Recorded));
        assert!(!install_late_read(&mut states, 22, "wrong", LateReadState::PreludeOnly));
        assert!(!install_late_read(&mut states, 11, "wrong", LateReadState::Recorded));
        assert_eq!(late_read_state(None, true, false), None);
        assert_eq!(late_read_state(None, false, true), None);
        assert_eq!(late_read_state(Some((0x400, 0x400)), false, false), None);
    }

    #[test]
    fn cpu_b87_deferred_srv_materializes_before_first_actual_ordinary_barrier() {
        use super::{FALLBACK_SRV, LateReadState, record_native_state, late_read_state, install_late_read};
        use std::collections::HashMap;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let mut states = HashMap::new();
        // Baseline first use of an unrelated native resource is unchanged.
        assert_eq!(record_native_state(&mut states, 1, "ordinary", COPY_DEST, false), (true, None));
        // A copy after a potential sparse draw must preserve the SRV
        // before-state in its actual native barrier, even if fallback
        // is not selected on the first execution.
        assert_eq!(record_native_state(&mut states, 2, "paired", COPY_DEST, true),
            (true, Some(FALLBACK_SRV)));
        assert_eq!(states[&2], (FALLBACK_SRV, COPY_DEST, "paired"));
        assert_eq!(record_native_state(&mut states, 2, "paired", COPY_SOURCE, true),
            (false, Some(COPY_DEST)));
        assert_eq!(late_read_state(Some((FALLBACK_SRV, COPY_SOURCE)), true, true),
            Some(LateReadState::Recorded));
        // Late fallback cannot erase or reorder a real recorded barrier.
        assert!(install_late_read(&mut states, 2, "paired", LateReadState::Recorded));
        assert_eq!(states[&2], (FALLBACK_SRV, COPY_SOURCE, "paired"));
        // A first actual SRV use needs no in-list barrier.
        assert_eq!(record_native_state(&mut states, 3, "read", FALLBACK_SRV, true), (true, None));
        assert_eq!(states[&3], (FALLBACK_SRV, FALLBACK_SRV, "read"));
    }

    #[test]
    fn cpu_b80_host_discovers_all_spans_and_rejects_missing_pins() {
        use std::collections::HashSet;
        let expected = HashSet::from([101, 102]);
        let mut discovery = Vec::new();
        let released = super::collect_span_rewrites(&[1, 2, 3], &expected, |span| {
            discovery.push(span);
            Some(match span {
                1 => vec![101],
                2 => vec![],
                3 => vec![102, 101],
                _ => unreachable!(),
            })
        }, |pin| *pin).unwrap();
        assert_eq!(discovery, [1, 2, 3]);
        assert_eq!(released, [(1, vec![101]), (2, vec![]), (3, vec![102, 101])]);
        assert!(super::collect_span_rewrites(&[1, 2], &expected,
            |_| Some(vec![101]), |pin| *pin).is_none());
        assert!(super::collect_span_rewrites(&[1, 2], &expected,
            |span| (span == 1).then_some(vec![101, 102]), |pin| *pin).is_none());
        assert!(super::collect_span_rewrites(&[1], &expected,
            |_| Some(vec![101, 102, 103]), |pin| *pin).is_none());
        assert!(super::sealed_sparse_slots_match(&expected, [(1, 3, 101), (1, 4, 102), (2, 3, 101)]));
        assert!(!super::sealed_sparse_slots_match(&expected, [(1, 3, 101)]));
        assert!(!super::sealed_sparse_slots_match(&expected, [(1, 3, 101), (1, 4, 102), (1, 5, 103)]));
        assert!(!super::sealed_sparse_slots_match(&expected, [(1, 3, 101), (1, 3, 102)]));
        assert!(super::sealed_sparse_slots_match(&HashSet::new(), []));
        assert!(!super::sealed_sparse_slots_match(&HashSet::new(), [(1, 3, 101)]));
    }

    #[test]
    fn cpu_b84_fallback_preflights_all_slots_and_upload_before_rewriting() {
        use std::cell::RefCell;
        use std::collections::HashSet;
        let events = RefCell::new(Vec::new());
        let expected = HashSet::from([101, 102]);
        for (complete, staged) in [(false, true), (true, false), (true, true)] {
            events.borrow_mut().clear();
            let plans = super::collect_span_rewrites(&[1, 2, 3], &expected, |span| {
                events.borrow_mut().push(span);
                Some(match span {
                    1 => vec![101],
                    2 => vec![],
                    3 if complete => vec![102, 101],
                    3 => vec![101],
                    _ => unreachable!(),
                })
            }, |pin| *pin);
            let ok = super::apply_prepared_span_rewrites(plans.as_deref(), || {
                events.borrow_mut().push(4);
                staged
            }, |_, _| true, |span, slots| {
                assert!(!slots.is_empty());
                events.borrow_mut().push(10 + span);
                true
            });
            assert_eq!(ok, complete && staged);
            assert_eq!(*events.borrow(), if !complete { vec![1, 2, 3] }
                else if !staged { vec![1, 2, 3, 4] }
                else { vec![1, 2, 3, 4, 11, 13] });
        }
    }

    #[test]
    fn cpu_b149_late_span_refusal_precedes_every_descriptor_write() {
        let plans = [(1, vec![10]), (2, vec![20])];
        let mut writes = Vec::new();
        assert!(!super::apply_prepared_span_rewrites(Some(&plans), || true,
            |span, _| *span != 2, |span, _| { writes.push(*span); true }));
        assert!(writes.is_empty());
        assert!(super::apply_prepared_span_rewrites(Some(&plans), || true,
            |_, _| true, |span, _| { writes.push(*span); true }));
        assert_eq!(writes, [1, 2]);
    }

    #[test]
    fn cpu_b86_reserved_rollback_drops_only_unsent_failed_serial_owners() {
        use std::sync::{Arc, Mutex};
        struct Frozen {
            serial: u64,
            reserved: bool,
            occurrence: u32,
            drops: Arc<Mutex<Vec<u32>>>,
        }
        impl Drop for Frozen {
            fn drop(&mut self) {
                self.drops.lock().unwrap().push(self.occurrence);
            }
        }
        let drops = Arc::new(Mutex::new(Vec::new()));
        let make = |serial, reserved, occurrence| Frozen { serial, reserved, occurrence, drops: drops.clone() };
        let mut ready = vec![make(5, true, 1), make(8, false, 2), make(5, true, 3), make(9, true, 4)];
        assert!(super::rollback_reserved_occurrence(&mut ready, 5, |item| (item.serial, item.reserved)));
        assert_eq!(*drops.lock().unwrap(), [1, 3]);
        assert_eq!(ready.iter().map(|item| item.occurrence).collect::<Vec<_>>(), [2, 4]);
        assert!(!super::rollback_reserved_occurrence(&mut ready, 8, |item| (item.serial, item.reserved)));
        assert_eq!(*drops.lock().unwrap(), [1, 3]);
        assert!(super::rollback_reserved_occurrence(&mut ready, 5, |item| (item.serial, item.reserved)));
        assert_eq!(ready.len(), 2);
    }

    #[test]
    fn cpu_reserved19_mapping_occurs_at_exact_send_boundary() {
        use std::cell::RefCell;
        let events = RefCell::new(Vec::new());
        // Two successful frozen uploads. The first recording has no
        // mapping; the third was refused and contributed no mapping.
        // The original queue cut at 5 is retained.
        for (from, to) in [(0, 5), (5, 9)] {
            super::send_mapping_segments(from, to, [(2, 19), (7, 20)],
                |range| events.borrow_mut().push(format!("send {}..{}", range.start, range.end)),
                |serial| events.borrow_mut().push(format!("map {serial}")));
        }
        assert_eq!(events.into_inner(), [
            "send 0..2", "map 19", "send 2..5", "send 5..7", "map 20", "send 7..9",
        ]);
    }

    #[test]
    fn cpu_cross_consumer_list_preparation_tracks_serial_and_mip() {
        let mut steps = super::Deferred::default();
        assert!(!steps.texture_prepared(11, 0));
        steps.note_texture_prepared(11, 2);
        assert!(steps.texture_prepared(11, 2));
        assert!(!steps.texture_prepared(11, 1));
        assert!(!steps.texture_prepared(12, 2));
        steps.note_texture_prepared(11, 0);
        assert!(steps.texture_prepared(11, 0));
        steps.title_written_range(Some((usize::MAX - 0x1000, 0x100)));
        assert!(!steps.texture_prepared(11, 0));
    }

    #[test]
    fn cpu_cross_consumer_host_write_is_local_until_successful_submission() {
        use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
        let committed = Arc::new(AtomicBool::new(false));
        let mut recording = super::Deferred::default();
        let epoch = recording.note_texture_written_generation(31, super::TextureWrite::Whole);
        assert!(recording.texture_written(31));
        assert!(!recording.texture_written(32));
        let prepared = Arc::new(AtomicBool::new(false));
        let before = prepared.clone();
        recording.defer_before_submit(move || before.store(true, Ordering::Release));
        let submitted = committed.clone();
        let after_preparation = prepared.clone();
        recording.defer_after_texture_write(epoch, move |submission| {
            assert!(after_preparation.load(Ordering::Acquire)); assert_eq!(submission, 7);
            submitted.store(true, Ordering::Release);
        });
        assert!(!committed.load(Ordering::Acquire));
        for callback in recording.take_before_submit() {
            callback();
        }
        assert!(prepared.load(Ordering::Acquire));
        for callback in recording.take_after_submit() {
            callback(7);
        }
        assert!(committed.load(Ordering::Acquire));

        let dropped = Arc::new(AtomicBool::new(false));
        let pending_dropped = Arc::new(AtomicBool::new(false));
        let mut abandoned = super::Deferred::default();
        let epoch = abandoned.note_texture_written_generation(33, super::TextureWrite::Whole);
        let not_submitted = dropped.clone();
        struct Pending(Arc<AtomicBool>);
        impl Drop for Pending {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let pending = Arc::new(std::sync::Mutex::new(Pending(pending_dropped.clone())));
        let before = pending.clone();
        abandoned.defer_before_submit(move || {
            let _pending = before.lock().unwrap_or_else(|e| e.into_inner());
        });
        let after = pending.clone();
        abandoned.defer_after_texture_write(epoch, move |_| {
            let _pending = after.lock().unwrap_or_else(|e| e.into_inner());
            not_submitted.store(true, Ordering::Release);
        });
        drop(pending);
        drop(abandoned);
        assert!(!dropped.load(Ordering::Acquire));
        assert!(pending_dropped.load(Ordering::Acquire));
    }

    #[test]
    fn cpu_title_write_cancels_earlier_host_write_and_later_write_reestablishes_it() {
        use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
        let committed = Arc::new(AtomicBool::new(false));
        let mut recording = super::Deferred::default();
        let epoch = recording.note_texture_written_generation(41, super::TextureWrite::Whole);
        let earlier = committed.clone();
        recording.defer_after_texture_write(epoch, move |_| earlier.store(true, Ordering::Release));

        // The later title step invalidates list-local writes and the pending
        // callback. Running after-submit work cannot publish the stale write.
        recording.title_written_range(Some((usize::MAX - 0x1000, 0x100)));
        assert!(!recording.texture_written(41));
        for callback in recording.take_after_submit() {
            callback(8);
        }
        assert!(!committed.load(Ordering::Acquire));

        // A host write recorded after the title step belongs to the new epoch.
        let epoch = recording.note_texture_written_generation(41, super::TextureWrite::Whole);
        assert!(recording.texture_written(41));
        let later = committed.clone();
        recording.defer_after_texture_write(epoch, move |_| later.store(true, Ordering::Release));
        for callback in recording.take_after_submit() {
            callback(9);
        }
        assert!(committed.load(Ordering::Acquire));
    }

    #[test]
    fn cpu_cross_consumer_tracks_texture_write_subresources_and_regions() {
        let mut recording = super::Deferred::default();
        recording.note_texture_written(51, super::TextureWrite::Region(super::TextureWriteRegion {
            subresource: 0,
            left: 4,
            top: 8,
            front: 0,
            right: 20,
            bottom: 24,
            back: 1,
        }));
        assert!(!recording.texture_written(51));
        assert!(!recording.texture_subresource_written(51, 0));
        assert!(!recording.texture_subresource_written(51, 1));
        assert_eq!(recording.texture_write_regions(51, 0).len(), 1);
        assert!(recording.texture_write_regions(51, 1).is_empty());

        recording.note_texture_written(51, super::TextureWrite::Subresource(0));
        assert!(recording.texture_subresource_written(51, 0));
        assert!(!recording.texture_subresource_written(51, 1));
        assert!(recording.texture_write_regions(51, 0).is_empty());
        // A title write invalidates the upload-planning cache, not
        // native GPU commands already recorded in this same list.
        assert!(recording.native_texture_writes.contains(&51));
        recording.note_texture_written(51, super::TextureWrite::Whole);
        assert!(recording.texture_written(51));
        assert!(recording.texture_subresource_written(51, 1));
        recording.title_written_range(Some((usize::MAX - 0x1000, 0x100)));
        assert!(!recording.texture_written(51));
        assert!(!recording.texture_subresource_written(51, 0));
        assert!(recording.texture_write_regions(51, 0).is_empty());

        recording.note_texture_written(52, super::TextureWrite::UnknownSubresource(0));
        assert!(!recording.texture_written(52));
        assert!(recording.texture_subresource_written(52, 0));
        assert!(!recording.texture_subresource_written(52, 1));
        assert!(recording.texture_write_regions(52, 0).is_empty());
        assert!(recording.native_texture_writes.contains(&51));
        assert!(recording.native_texture_writes.contains(&52));
        assert!(super::Deferred::default().native_texture_writes.is_empty());
    }

    /// Two flights and what follows each: nothing of the second lands
    /// before the card has run it, and nothing behind a flight lands
    /// before the flight.
    #[test]
    fn flights_land_in_the_order_they_were_sent() {
        // Flight (fence 5), its write, a signal, flight (fence 6), its write.
        let line = [Some(5), None, None, Some(6), None];
        assert_eq!(landable(&line, 4), 0);
        assert_eq!(landable(&line, 5), 3);
        assert_eq!(landable(&line, 6), 5);
        assert_eq!(landable(&line, u64::MAX), 0);
        // Signals with no flight ahead land at once; behind one they wait.
        assert_eq!(landable(&[None, None], 0), 2);
        assert_eq!(landable(&[None, Some(9), None], 8), 1);
        assert_eq!(landable(&[], 3), 0);
        // After the first three landed, the rest when its turn comes.
        assert_eq!(landable(&line[3..], 5), 0);
        assert_eq!(landable(&line[3..], 6), 2);
    }

    #[test]
    fn submission_wait_requires_event_and_real_fence_progress() {
        assert!(completion_confirmed(8, 8, true));
        assert!(completion_confirmed(8, 9, true));
        assert!(!completion_confirmed(8, 7, true));
        assert!(!completion_confirmed(8, 8, false));
        assert!(!completion_confirmed(8, u64::MAX, true));
        assert_eq!(landable(&[None, Some(8), None], u64::MAX), 0);
    }

    /// A piece flagged under one range of a plan is fetched under every
    /// range that holds a part of it; pieces of other copies are not.
    #[test]
    fn a_piece_flagged_under_one_range_is_fetched_under_all() {
        let (a, b) = (0x1000usize, 0x2000usize);
        // Copy a: piece 3 under two ranges, flagged under the first only;
        // piece 4 not flagged; copy b: piece 3 not flagged, piece 9 flagged.
        let flags = [(a, 3, true), (a, 4, false), (a, 3, false), (b, 3, false), (b, 9, true)];
        let fetch = flagged_pieces(&flags);
        assert!(fetch.contains(&(a, 3)));
        assert!(!fetch.contains(&(a, 4)));
        assert!(!fetch.contains(&(b, 3)));
        assert!(fetch.contains(&(b, 9)));
        assert_eq!(fetch.len(), 2);
    }
