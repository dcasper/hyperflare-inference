# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Helios-ABI RoCE adapter over canonical ``b12x.comm.roce`` and ``flare_heliopause.RoceProxy``."""

from __future__ import annotations

import contextlib as _contextlib
import inspect as _inspect
import ipaddress as _ipaddress
import os as _os
import socket as _socket
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Optional

import torch
from torch.distributed import ProcessGroup

from b12x.comm.roce import _proxy as _b12x_proxy
try:
    from b12x.comm.roce import intrinsics
except ImportError:
    intrinsics = None  # type: ignore[assignment]
from b12x.comm.roce._preparation import (
    plan as _b12x_plan,
    query_from_runtime,
)
from b12x.comm.roce._tuning import RoceQuery
import b12x.comm.roce.roce_oneshot as _b12x_roce_oneshot
from b12x.comm.roce.roce_oneshot import (
    API_VERSION,
    DEFAULT_BLOCKS,
    DEFAULT_LANES,
    DEFAULT_MAX_GATHER_BYTES,
    DEFAULT_MAX_SIZE,
    DEFAULT_PIPE_BLOCKS,
    DEFAULT_PIPE_CHUNK_BYTES,
    DEFAULT_THREADS,
    DEFAULT_VARLEN_BLOCKS,
    DEFAULT_VARLEN_CHUNK_BYTES,
    SUPPORTED_DTYPES,
    SUPPORTED_WORLD_SIZES,
    RoceOneshotAllReduce as _B12xRoceAllReduce,
    default_gid_index as _b12x_default_gid_index,
    discover_hcas as _b12x_discover_hcas,
)
DEFAULT_SPIN_LIMIT = getattr(_b12x_roce_oneshot, "DEFAULT_SPIN_LIMIT", 200_000_000)
from b12x.preparation import FrozenMapping

from . import _proxy

PROXY_ABI_VERSION = int(_b12x_proxy.ABI_VERSION)
_BOUND_PROXY = _proxy.for_abi(PROXY_ABI_VERSION)
_B12X_INIT_PARAMS = frozenset(_inspect.signature(_B12xRoceAllReduce.__init__).parameters)


def _retained_storage_scope():
    """Route persistent RoCE scratch buffers into active ``CoreStorage.retained_storage()``."""
    from ignition.preparation.persistent import active_core_storage

    storage = active_core_storage()
    return nullcontext() if storage is None else storage.retained_storage()


def _tcp_ipv4_for_iface(target: str):
    import fcntl, struct
    if target and target != "auto":
        try:
            ip = _ipaddress.IPv4Address(target)
            return _ipaddress.IPv4Interface(f"{ip}/24")
        except ValueError:
            pass
    try:
        candidates = [target] if (target and target != "auto") else [
            n for _, n in _socket.if_nameindex() if n != "lo"
        ]
    except OSError:
        candidates = []
    sock = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
    try:
        for ifname in candidates:
            try:
                packed = struct.pack("256s", ifname.encode()[:15])
                addr = _socket.inet_ntoa(fcntl.ioctl(sock.fileno(), 0x8915, packed)[20:24])
                mask_bytes = fcntl.ioctl(sock.fileno(), 0x891B, packed)[20:24]
                prefix = bin(int.from_bytes(mask_bytes, "big")).count("1")
                ip = _ipaddress.IPv4Address(addr)
                if not ip.is_loopback:
                    return _ipaddress.IPv4Interface(f"{ip}/{prefix}")
            except OSError:
                continue
    finally:
        sock.close()
    return None


def _tcp_endpoint(name: str):
    from b12x.comm.roce._routes import Endpoint
    raw = name[4:] if name.startswith("tcp:") else name
    ipv4 = _tcp_ipv4_for_iface(raw)
    resolved_name = f"tcp:{ipv4.ip}" if ipv4 is not None else name
    return Endpoint(resolved_name, ipv4, None, None, ())


@_contextlib.contextmanager
def _roce_adapter_patch(hca_names, *, bind_proxy: bool):
    tcp_env = (
        _os.environ.get("FLARE_TCP_TRANSPORT", "").lower() in ("1", "true", "yes")
        or bool(_os.environ.get("FLARE_TCP_IFACE", ""))
    )
    use_tcp = bool(hca_names and all(n.startswith("tcp:") for n in hca_names)) or (not hca_names and tcp_env)
    if not use_tcp and not bind_proxy:
        yield
        return
    ro = _b12x_roce_oneshot
    saved = {}
    if bind_proxy:
        for attr, val in (
            ("Layout", _BOUND_PROXY.Layout),
            ("Proxy", _BOUND_PROXY.Proxy),
            ("_load_proxy_library", _BOUND_PROXY.load),
        ):
            if hasattr(ro, attr):
                saved[attr] = getattr(ro, attr)
                setattr(ro, attr, val)
    if use_tcp:
        orig_resolve = ro._resolve_hcas_and_gids
        orig_endpoints = ro.local_endpoints
        saved["_resolve_hcas_and_gids"] = orig_resolve
        saved["local_endpoints"] = orig_endpoints

        def _patched_resolve(hca_names=None, gid_index=None, gid_indices=None, **kwargs):
            if hca_names and all(n.startswith("tcp:") for n in hca_names):
                eps = tuple(_tcp_endpoint(n).name for n in hca_names)
                return eps, tuple(0 for _ in eps)
            if not hca_names and tcp_env:
                iface = _os.environ.get("FLARE_TCP_IFACE", "") or "auto"
                spec = iface if iface.startswith("tcp:") else f"tcp:{iface}"
                return (_tcp_endpoint(spec).name,), (0,)
            return orig_resolve(hca_names=hca_names, gid_index=gid_index, gid_indices=gid_indices, **kwargs)

        def _patched_endpoints(names, gid_index, **kwargs):
            if names and all(n.startswith("tcp:") for n in names):
                return tuple(_tcp_endpoint(n) for n in names)
            return orig_endpoints(names, gid_index, **kwargs)

        ro._resolve_hcas_and_gids = _patched_resolve
        ro.local_endpoints = _patched_endpoints
    try:
        yield
    finally:
        for attr, val in saved.items():
            setattr(ro, attr, val)


class AllReduce(_B12xRoceAllReduce):
    """Canonical ``b12x.comm.roce.AllReduce`` bound to Helios's Rust proxy without env-var switches."""

    def __init__(
        self,
        *,
        exchange_group: ProcessGroup,
        device: torch.device | int | str,
        max_size: int = DEFAULT_MAX_SIZE,
        max_gather_bytes: int = DEFAULT_MAX_GATHER_BYTES,
        hca_names: Optional[Sequence[str]] = None,
        gid_index: Optional[int] = None,
        gid_indices: Optional[Sequence[int]] = None,
        threads: int = DEFAULT_THREADS,
        blocks: int = DEFAULT_BLOCKS,
        pipe_bytes: int = 0,
        pipe_threshold: Optional[int] = None,
        pipe_blocks: int = DEFAULT_PIPE_BLOCKS,
        pipe_chunk_bytes: int = DEFAULT_PIPE_CHUNK_BYTES,
        region_allocator: Optional[Callable[[int], torch.Tensor]] = None,
        max_varlen_bytes: int = 0,
        varlen_blocks: int = DEFAULT_VARLEN_BLOCKS,
        varlen_chunk_bytes: int = DEFAULT_VARLEN_CHUNK_BYTES,
        ring: bool = False,
        ring_open: bool = False,
        ring_rsag_allreduce: bool = False,
        lanes: Optional[int] = None,
        relay: Optional[bool] = None,
        spin_limit: int = DEFAULT_SPIN_LIMIT,
        traffic_class: int = 0,
    ) -> None:
        kwargs = dict(
            exchange_group=exchange_group,
            device=device,
            max_size=max_size,
            max_gather_bytes=max_gather_bytes,
            hca_names=hca_names,
            gid_index=gid_index,
            gid_indices=gid_indices,
            threads=threads,
            blocks=blocks,
            pipe_bytes=pipe_bytes,
            pipe_threshold=pipe_threshold,
            pipe_blocks=pipe_blocks,
            pipe_chunk_bytes=pipe_chunk_bytes,
            region_allocator=region_allocator,
            max_varlen_bytes=max_varlen_bytes,
            varlen_blocks=varlen_blocks,
            varlen_chunk_bytes=varlen_chunk_bytes,
            ring=ring,
            ring_open=ring_open,
            ring_rsag_allreduce=ring_rsag_allreduce,
            lanes=DEFAULT_LANES if lanes is None else lanes,
            relay=True if relay is None else relay,
        )
        optional_kwargs = {
            "spin_limit": spin_limit,
            "traffic_class": traffic_class,
            "proxy_backend": _BOUND_PROXY,
            "use_env": False,
            "resource_scope": _retained_storage_scope,
        }
        for k, v in optional_kwargs.items():
            if k in _B12X_INIT_PARAMS:
                kwargs[k] = v
        bind_proxy = "proxy_backend" not in _B12X_INIT_PARAMS
        with _roce_adapter_patch(hca_names, bind_proxy=bind_proxy):
            super().__init__(**kwargs)

    def native_description(self):
        bind_proxy = "proxy_backend" not in _B12X_INIT_PARAMS
        with _roce_adapter_patch(self.hca_names, bind_proxy=bind_proxy):
            return super().native_description()


def plan(
    query: RoceQuery,
    *,
    runtime,
    invocation: FrozenMapping = FrozenMapping(),
    override=None,
):
    """Build a canonical RoCE preparation plan whose resource allocation uses ``retained_storage()``."""
    params = _inspect.signature(_b12x_plan).parameters
    extra = {"resource_scope": _retained_storage_scope} if "resource_scope" in params else {}
    return _b12x_plan(
        query,
        runtime=runtime,
        invocation=invocation,
        override=override,
        **extra,
    )


def default_gid_index() -> int:
    """Return the first active HCA's RoCE v2 IPv4 GID index without reading env vars."""
    params = _inspect.signature(_b12x_default_gid_index).parameters
    return _b12x_default_gid_index(use_env=False) if "use_env" in params else _b12x_default_gid_index()


def discover_hcas(gid_index: Optional[int] = None) -> tuple[str, ...]:
    """Return active RDMA devices without reading env vars."""
    params = _inspect.signature(_b12x_discover_hcas).parameters
    return (
        _b12x_discover_hcas(gid_index=gid_index, use_env=False)
        if "use_env" in params
        else _b12x_discover_hcas(gid_index=gid_index)
    )


def is_supported(device: torch.device | int | str | None = None) -> bool:
    """True on an integrated GPU with at least one active RDMA device, without reading env vars."""
    if not torch.cuda.is_available():
        return False
    if device is None:
        index = torch.cuda.current_device()
    else:
        dev = torch.device(device)
        if dev.type != "cuda":
            return False
        index = torch.cuda.current_device() if dev.index is None else dev.index
    props = torch.cuda.get_device_properties(index)
    if not getattr(props, "is_integrated", False):
        return False
    try:
        return len(discover_hcas()) > 0
    except ValueError:
        return False


__all__ = [
    "API_VERSION",
    "PROXY_ABI_VERSION",
    "AllReduce",
    "DEFAULT_MAX_GATHER_BYTES",
    "DEFAULT_MAX_SIZE",
    "SUPPORTED_DTYPES",
    "SUPPORTED_WORLD_SIZES",
    "RoceQuery",
    "intrinsics",
    "plan",
    "query_from_runtime",
    "default_gid_index",
    "discover_hcas",
    "is_supported",
]
