"""Reproducible localhost UDP packet experiment for selected OODA topologies."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import random
import socket
import threading
import time
from typing import Final

from ooda_topology.core import Edge


HOST: Final[str] = "127.0.0.1"


@dataclass(frozen=True, slots=True)
class UdpEnvironmentConfig:
    packet_count: int = 32
    loss_probability: float = 0.05
    base_delay_seconds: float = 0.002
    jitter_seconds: float = 0.001
    deadline_seconds: float = 0.1
    startup_seconds: float = 0.08
    drain_seconds: float = 0.15


def _seed_for(seed: int, packet_id: int, edge: Edge) -> int:
    raw = f"{seed}|{packet_id}|{edge[0]}|{edge[1]}".encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def run_udp_experiment(
    *,
    nodes: tuple[str, ...],
    root_node: str,
    edges: tuple[Edge, ...],
    seed: int,
    config: UdpEnvironmentConfig = UdpEnvironmentConfig(),
) -> dict[str, object]:
    """Run one actual localhost UDP forwarding experiment and return measurements."""

    if root_node not in nodes or any(source not in nodes or target not in nodes for source, target in edges):
        raise ValueError("UDP experiment graph contains an unknown node")
    outgoing: dict[str, tuple[Edge, ...]] = {
        node: tuple(edge for edge in edges if edge[0] == node) for node in nodes
    }
    sockets: dict[str, socket.socket] = {}
    ports: dict[str, int] = {}
    stop = threading.Event()
    first_seen: dict[tuple[str, int], float] = {}
    lock = threading.Lock()
    forwarded: dict[tuple[str, int], bool] = {}
    observed_udp_packets = 0
    observed_lock = threading.Lock()

    for node in nodes:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((HOST, 0))
        sock.settimeout(0.02)
        sockets[node] = sock
        ports[node] = int(sock.getsockname()[1])

    def send_edge(edge: Edge, payload: bytes, packet_id: int) -> None:
        rng = random.Random(_seed_for(seed, packet_id, edge))
        if rng.random() < config.loss_probability:
            return
        delay = max(0.0, config.base_delay_seconds + rng.uniform(-config.jitter_seconds, config.jitter_seconds))
        time.sleep(delay)
        try:
            sockets[edge[0]].sendto(payload, (HOST, ports[edge[1]]))
        except OSError:
            return

    def forward(node: str, packet_id: int, timestamp: float, payload: bytes) -> None:
        key = (node, packet_id)
        with lock:
            if key in forwarded:
                return
            forwarded[key] = True
        for edge in outgoing[node]:
            send_edge(edge, payload, packet_id)

    def worker(node: str) -> None:
        nonlocal observed_udp_packets
        while not stop.is_set():
            try:
                payload, _ = sockets[node].recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                return
            with observed_lock:
                observed_udp_packets += 1
            try:
                message = json.loads(payload.decode("utf-8"))
                packet_id = int(message["packet_id"])
                timestamp = float(message["timestamp"])
            except (ValueError, KeyError, json.JSONDecodeError, UnicodeDecodeError):
                continue
            with lock:
                first_seen.setdefault((node, packet_id), time.perf_counter() - timestamp)
            forward(node, packet_id, timestamp, payload)

    threads = [threading.Thread(target=worker, args=(node,), daemon=True) for node in nodes]
    for thread in threads:
        thread.start()
    time.sleep(config.startup_seconds)
    started = time.perf_counter()
    for packet_id in range(config.packet_count):
        timestamp = time.perf_counter()
        payload = json.dumps({"packet_id": packet_id, "timestamp": timestamp}, separators=(",", ":")).encode("utf-8")
        for edge in outgoing[root_node]:
            send_edge(edge, payload, packet_id)
    time.sleep(config.drain_seconds)
    stop.set()
    for sock in sockets.values():
        sock.close()
    for thread in threads:
        thread.join(timeout=0.1)
    elapsed = time.perf_counter() - started
    followers = tuple(node for node in nodes if node != root_node)
    rates = {
        node: sum((node, packet_id) in first_seen for packet_id in range(config.packet_count)) / config.packet_count
        for node in followers
    }
    latency_values = [
        value * 1000.0
        for (node, _), value in first_seen.items()
        if node != root_node
    ]
    latency_values.sort()
    p95 = latency_values[min(len(latency_values) - 1, int(0.95 * len(latency_values)))] if latency_values else float("nan")
    deadline_success = sum(value <= config.deadline_seconds for value in (v / 1000.0 for v in latency_values)) / (len(followers) * config.packet_count) if followers else 0.0
    return {
        "seed": seed,
        "node_count": len(nodes),
        "root_node": root_node,
        "network_packet_delivery_rate": sum(rates.values()) / len(rates) if rates else 0.0,
        "node_packet_delivery_rate_min": min(rates.values()) if rates else 0.0,
        "node_packet_delivery_rate_mean": sum(rates.values()) / len(rates) if rates else 0.0,
        "p95_end_to_end_latency_ms": p95,
        "deadline_success_rate": deadline_success,
        "observed_udp_packets": observed_udp_packets,
        "wall_seconds": elapsed,
        "follower_count": len(followers),
    }


__all__ = ["UdpEnvironmentConfig", "run_udp_experiment"]
