from __future__ import annotations

from ooda_topology.reconfiguration.step84_udp_environment import UdpEnvironmentConfig, run_udp_experiment


def test_udp_environment_runs_real_loopback_and_delivers_packets() -> None:
    result = run_udp_experiment(
        nodes=("OBS1", "ORI1", "DEC1", "ACT1"),
        root_node="OBS1",
        edges=(("OBS1", "ORI1"), ("ORI1", "DEC1"), ("DEC1", "ACT1")),
        seed=8401,
        config=UdpEnvironmentConfig(packet_count=4, loss_probability=0.0, base_delay_seconds=0.0001, jitter_seconds=0.0, drain_seconds=0.04),
    )
    assert result["network_packet_delivery_rate"] == 1.0
    assert result["observed_udp_packets"] >= 12
    assert result["p95_end_to_end_latency_ms"] >= 0.0
