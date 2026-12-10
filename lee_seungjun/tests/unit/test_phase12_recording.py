from types import SimpleNamespace as NS

from suction_sim.recording import trajectory_digest


def test_digest_covers_accepted_trajectory_payload_and_timing():
    duration = NS(sec=0,nanosec=40_000_000)
    point = NS(positions=[.1],velocities=[.7],accelerations=[],effort=[],time_from_start=duration)
    message = NS(header=NS(frame_id="base_link",stamp=NS(sec=0,nanosec=0)),joint_names=["j1"],points=[point])
    before = trajectory_digest(message)
    assert trajectory_digest(message)==before
    duration.nanosec += 1
    assert trajectory_digest(message)!=before
    duration.nanosec -= 1
    assert trajectory_digest(message)==before
    point.velocities[0] = .8
    assert trajectory_digest(message)!=before
