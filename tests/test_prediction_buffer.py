from app.config import Config
from app.core.detector import Track, TrackFilter


def test_sync_defaults():
    cfg = Config()
    assert cfg.stream_mode == "sync"
    assert cfg.detect_every_n == 2
    assert cfg.track_min_hits == 2
    assert cfg.track_create_conf == 0.16
    assert cfg.track_max_missed == 1


def test_track_filter_rejects_one_frame_fp_and_low_conf():
    tf = TrackFilter(min_hits=2, create_conf=0.35, max_missed=1)

    # Frame 1: one-off FP (id=1) and low-conf noise (id=2)
    out1 = tf.update([
        Track(1, 100.0, 200.0, (90, 150, 110, 200), conf=0.8),
        Track(2, 300.0, 200.0, (290, 150, 310, 200), conf=0.22),
    ])
    assert out1 == []
    assert tf.active_tracks() == []

    # Frame 2: id=1 disappears (dropped), id=2 stays low-conf, id=3 appears
    out2 = tf.update([
        Track(2, 305.0, 200.0, (295, 150, 315, 200), conf=0.22),
        Track(3, 400.0, 200.0, (390, 150, 410, 200), conf=0.7),
    ])
    assert out2 == []

    # Frame 3: id=3 matches consecutively -> confirmed
    out3 = tf.update([Track(3, 410.0, 200.0, (400, 150, 420, 200), conf=0.7)])
    assert [t.id for t in out3] == [3]
    assert out3[0].state == "new"


def test_track_filter_keeps_current_or_previous_detection_only():
    tf = TrackFilter(min_hits=2, create_conf=0.35, max_missed=1)
    t1 = Track(1, 100.0, 200.0, (90, 150, 110, 200), conf=0.8)
    t2 = Track(2, 250.0, 200.0, (240, 150, 260, 200), conf=0.8)

    tf.update([t1, t2])
    matched = tf.update([t1, t2])
    assert {t.id for t in matched} == {1, 2}

    # Miss t2 once -> still kept as matched in previous detection (state="prev", no extrapolation)
    after_one_miss = tf.update([t1])
    by_id = {t.id: t for t in after_one_miss}
    assert set(by_id) == {1, 2}
    assert by_id[1].state == "matched"
    assert by_id[2].state == "prev"
    assert by_id[2].box == t2.box

    # Miss t2 a second consecutive time -> dropped!
    after_two_misses = tf.update([t1])
    assert [t.id for t in after_two_misses] == [1]

    tf.reset()
    assert tf.active_tracks() == []
