"""Unit tests for IntermediateBuffer and all 3 modes of ConfigurableBufferTrigger."""

from __future__ import annotations

import unittest

from memory.buffer import BufferCapacityError, InMemoryEpisodeBuffer, IntermediateBuffer
from memory.interfaces import ErrorAggregation, TriggerMode
from memory.schemas import PredictionEpisode, ReferentialIntegrityError, SchemaValidationError
from memory.trigger import (
    AdaptiveBufferTrigger,
    BufferTriggerConfig,
    ConfigurableBufferTrigger,
)


def _ep(
    episode_id: str,
    *,
    prediction_error: float = 0.2,
    round_index: int = 0,
    created_at: str = "2026-11-28T10:00:00+00:00",
) -> PredictionEpisode:
    return PredictionEpisode(
        episode_id=episode_id,
        input_text=f"Question for {episode_id}",
        model_expectation="model_guess",
        actual_reference="ground_truth",
        prediction_error=prediction_error,
        round_index=round_index,
        created_at=created_at,
    )


class TestIntermediateBuffer(unittest.TestCase):
    def test_append_no_time_decay_and_drain(self) -> None:
        buf = IntermediateBuffer()
        self.assertIs(InMemoryEpisodeBuffer, IntermediateBuffer)
        self.assertTrue(buf.is_empty())

        old_ep = _ep("ep-old", prediction_error=0.3, round_index=0, created_at="2020-01-01T00:00:00+00:00")
        mid_ep = _ep("ep-mid", prediction_error=0.7, round_index=1, created_at="2023-06-15T12:00:00+00:00")
        new_ep = _ep("ep-new", prediction_error=0.1, round_index=1, created_at="2026-11-28T17:00:00+00:00")

        buf.append(old_ep)
        buf.extend([mid_ep, new_ep])

        self.assertFalse(buf.is_empty())
        self.assertEqual(buf.count(), 3)
        self.assertEqual(buf.list_pending(), (old_ep, mid_ep, new_ep))
        self.assertEqual(buf.peek_by_round(0), (old_ep,))
        self.assertEqual(buf.peek_by_round(1), (mid_ep, new_ep))
        self.assertAlmostEqual(buf.total_prediction_error(), 1.1)
        self.assertAlmostEqual(buf.peak_prediction_error(), 0.7)

        drained = buf.drain()
        self.assertEqual(drained, (old_ep, mid_ep, new_ep))
        self.assertEqual(buf.count(), 0)
        self.assertTrue(buf.is_empty())
        self.assertEqual(buf.list_pending(), ())

    def test_duplicate_id_capacity_and_clear(self) -> None:
        buf = IntermediateBuffer(capacity=2)
        ep1 = _ep("ep-1")
        ep2 = _ep("ep-2")
        ep3 = _ep("ep-3")

        buf.append(ep1)
        with self.assertRaises(ReferentialIntegrityError):
            buf.append(ep1)

        buf.append(ep2)
        with self.assertRaises(BufferCapacityError):
            buf.append(ep3)
        # Earlier items remain untouched
        self.assertEqual(buf.list_pending(), (ep1, ep2))

        buf.clear()
        self.assertEqual(buf.count(), 0)
        buf.append(ep3)
        self.assertEqual(buf.list_pending(), (ep3,))

    def test_buffer_validation_errors(self) -> None:
        for bad_cap in (0, -3, True):
            with self.assertRaises(SchemaValidationError):
                IntermediateBuffer(capacity=bad_cap)  # type: ignore[arg-type]

        buf = IntermediateBuffer(capacity=2)
        with self.assertRaises(SchemaValidationError):
            buf.append("not-an-episode")  # type: ignore[arg-type]
        with self.assertRaises(SchemaValidationError):
            buf.peek_by_round(-1)
        with self.assertRaises(SchemaValidationError):
            buf.peek_by_round(True)  # type: ignore[arg-type]
        with self.assertRaises(ReferentialIntegrityError):
            buf.extend([_ep("dup"), _ep("dup")])
        with self.assertRaises(BufferCapacityError):
            buf.extend([_ep("a"), _ep("b"), _ep("c")])
        self.assertEqual(buf.count(), 0)


class TestBufferTriggerModes(unittest.TestCase):
    def test_mode_a_max_episodes(self) -> None:
        trigger = ConfigurableBufferTrigger.for_max_episodes(3)
        self.assertFalse(trigger.evaluate([_ep("e1"), _ep("e2")], round_index=0).should_consolidate)

        decision = trigger.evaluate([_ep("e1"), _ep("e2"), _ep("e3")], round_index=0)
        self.assertTrue(decision.should_consolidate)
        self.assertEqual(decision.triggered_mode, TriggerMode.MAX_EPISODES)
        self.assertEqual(decision.reason, "max_episodes_reached")

    def test_mode_b_error_threshold_sum_and_peak(self) -> None:
        # Cumulative SUM mode
        sum_trigger = ConfigurableBufferTrigger.for_error_threshold(
            0.8,
            aggregation=ErrorAggregation.SUM,
            min_episodes=2,
        )
        # Single episode above 0.8 still waits because min_episodes=2
        self.assertFalse(
            sum_trigger.evaluate([_ep("e1", prediction_error=0.9)], round_index=0).should_consolidate
        )
        # Sum 0.3 + 0.4 = 0.7 < 0.8
        self.assertFalse(
            sum_trigger.evaluate(
                [_ep("e1", prediction_error=0.3), _ep("e2", prediction_error=0.4)],
                round_index=0,
            ).should_consolidate
        )
        # Sum 0.3 + 0.5 = 0.8 >= 0.8 -> fires
        sum_decision = sum_trigger.evaluate(
            [_ep("e1", prediction_error=0.3), _ep("e2", prediction_error=0.5)],
            round_index=0,
        )
        self.assertTrue(sum_decision.should_consolidate)
        self.assertEqual(sum_decision.triggered_mode, TriggerMode.ERROR_THRESHOLD)
        self.assertEqual(sum_decision.reason, "cumulative_error_threshold_reached")

        # PEAK mode
        peak_trigger = ConfigurableBufferTrigger.for_error_threshold(
            0.75,
            aggregation=ErrorAggregation.PEAK,
            min_episodes=1,
        )
        # Sum is 1.2 (> 0.75), but peak is 0.6 (< 0.75) -> should NOT fire
        self.assertFalse(
            peak_trigger.evaluate(
                [_ep("e1", prediction_error=0.6), _ep("e2", prediction_error=0.6)],
                round_index=0,
            ).should_consolidate
        )
        peak_decision = peak_trigger.evaluate(
            [_ep("e1", prediction_error=0.1), _ep("e2", prediction_error=0.8)],
            round_index=0,
        )
        self.assertTrue(peak_decision.should_consolidate)
        self.assertEqual(peak_decision.triggered_mode, TriggerMode.ERROR_THRESHOLD)
        self.assertEqual(peak_decision.reason, "peak_error_threshold_reached")

    def test_mode_c_round_boundary_and_manual_trigger(self) -> None:
        trigger = ConfigurableBufferTrigger.for_round_boundary(window_size_rounds=2)
        ep_r0 = [_ep("e1", round_index=0)]

        # Mid-round 0 does not fire
        self.assertFalse(trigger.evaluate(ep_r0, round_index=0, end_of_round=False).should_consolidate)
        # End of round 0 is not a 2-round window boundary yet
        self.assertFalse(trigger.evaluate(ep_r0, round_index=0, end_of_round=True).should_consolidate)

        # End of round 1 completes 2-round window -> fires
        boundary_decision = trigger.evaluate(ep_r0, round_index=1, end_of_round=True)
        self.assertTrue(boundary_decision.should_consolidate)
        self.assertEqual(boundary_decision.triggered_mode, TriggerMode.ROUND_BOUNDARY)
        self.assertEqual(boundary_decision.reason, "round_boundary")

        # Crossing into a new window (round 2 when buffered episode came from round 0) fires
        cross_decision = trigger.evaluate(ep_r0, round_index=2, end_of_round=False)
        self.assertTrue(cross_decision.should_consolidate)
        self.assertEqual(cross_decision.triggered_mode, TriggerMode.ROUND_BOUNDARY)
        self.assertEqual(cross_decision.reason, "round_window_crossed")

        # Manual force trigger fires even mid-round
        manual_decision = trigger.force_trigger(ep_r0, round_index=0)
        self.assertTrue(manual_decision.should_consolidate)
        self.assertEqual(manual_decision.triggered_mode, TriggerMode.ROUND_BOUNDARY)
        self.assertEqual(manual_decision.reason, "manual_trigger")

    def test_empty_buffer_never_triggers_and_config_validation(self) -> None:
        trigger = AdaptiveBufferTrigger(min_episodes=1, max_episodes=1, error_threshold=0.1)
        for kwargs in ({}, {"force": True}, {"end_of_round": True}):
            decision = trigger.evaluate([], round_index=0, **kwargs)
            self.assertFalse(decision.should_consolidate)
            self.assertEqual(decision.reason, "buffer_empty")
            self.assertIsNone(decision.triggered_mode)

        with self.assertRaises(SchemaValidationError):
            BufferTriggerConfig(modes=())
        with self.assertRaises(SchemaValidationError):
            BufferTriggerConfig(modes=(TriggerMode.MAX_EPISODES,), max_episodes=None)
        with self.assertRaises(SchemaValidationError):
            BufferTriggerConfig(modes=(TriggerMode.ERROR_THRESHOLD,), error_threshold=0.0)
        with self.assertRaises(SchemaValidationError):
            BufferTriggerConfig(
                modes=(TriggerMode.ERROR_THRESHOLD,),
                error_threshold=1.5,
                error_aggregation=ErrorAggregation.PEAK,
            )
        with self.assertRaises(SchemaValidationError):
            BufferTriggerConfig(
                modes=(TriggerMode.ERROR_THRESHOLD,),
                error_threshold=True,  # type: ignore[arg-type]
            )


if __name__ == "__main__":
    unittest.main()
