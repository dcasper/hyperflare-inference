/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! TCP-socket `VerbsBackend` for running Flare multi-host collectives over standard
//! Ethernet (e.g. Jetson clusters without RDMA/RoCE hardware).
//!
//! Each `"tcp:<iface-or-ipv4>"` device binds a `TcpListener` on the interface IPv4
//! address with an ephemeral port, publishing `(ipv4, port)` inside `HcaPortInfo`'s
//! IPv4-mapped GID and `lid`. Outgoing `post_rdma_write_chain` calls serialize all
//! ops in the chain into a single `TCP_NODELAY` write; the peer receiver validates
//! `(remote_addr, rkey, length)` against registered memory regions, copies payload
//! bytes directly into the pinned host region, and commits aligned 4/8-byte flag
//! writes with `Ordering::Release` atomic stores so GPU polling observes payload
//! before readiness flags on weakly-ordered aarch64 systems.

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use super::verbs::{
    CreatedQp, HcaPortInfo, IBV_WC_SUCCESS, LiveCq, LiveHca, LiveMr, LiveQp, LiveVerbs,
    QpConnectParams, RdmaWriteOp, RegisteredMr, VerbsBackend, WorkCompletion,
};

const TCP_MAX_INLINE: u32 = 256;
const TCP_IBV_MTU_4096: u32 = 5;
const TCP_FRAME_MAGIC: u32 = 0x4654_4350; // "FTCP"

#[derive(Clone, Copy)]
struct MrEntry {
    addr: u64,
    len: u64,
}

struct TcpHca {
    local_addr: SocketAddrV4,
    mrs: Arc<RwLock<Vec<Option<MrEntry>>>>,
    closed: Arc<AtomicBool>,
    accept_thread: Mutex<Option<JoinHandle<()>>>,
}

struct TcpCq {
    queue: Mutex<VecDeque<WorkCompletion>>,
}

struct TcpQp {
    cq: Arc<TcpCq>,
    stream: Mutex<Option<TcpStream>>,
    tx_buf: Mutex<Vec<u8>>,
}

struct TcpState {
    hcas: Mutex<Vec<Option<Arc<TcpHca>>>>,
    cqs: Mutex<Vec<Option<Arc<TcpCq>>>>,
    qps: Mutex<Vec<Option<Arc<TcpQp>>>>,
}

/// Pure-TCP `VerbsBackend` for multi-host serving without RDMA hardware.
#[derive(Clone)]
pub struct TcpVerbs {
    state: Arc<TcpState>,
}

impl Default for TcpVerbs {
    fn default() -> Self {
        Self::new()
    }
}

impl TcpVerbs {
    pub fn new() -> Self {
        Self {
            state: Arc::new(TcpState {
                hcas: Mutex::new(Vec::new()),
                cqs: Mutex::new(Vec::new()),
                qps: Mutex::new(Vec::new()),
            }),
        }
    }
}

/// True when `name` designates a TCP transport endpoint (`"tcp:<iface-or-ipv4>"`).
pub fn is_tcp_device_name(name: &str) -> bool {
    name.starts_with("tcp:")
}

/// Resolve `"tcp:<ipv4>"` or `"tcp:<netdev>"` to an IPv4 address.
fn resolve_tcp_ipv4(name: &str) -> Result<Ipv4Addr, String> {
    let target = name
        .strip_prefix("tcp:")
        .ok_or_else(|| format!("not a TCP device name: {name}"))?;
    if let Ok(ip) = target.parse::<Ipv4Addr>() {
        return Ok(ip);
    }
    #[cfg(target_os = "linux")]
    {
        if let Some((ip, _)) = crate::execution::roce_fabric::interface_ipv4(target) {
            return Ok(ip);
        }
    }
    Err(format!("cannot resolve IPv4 address for TCP device {name}"))
}

fn configure_tcp_stream(stream: &TcpStream) {
    let _ = stream.set_nodelay(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let fd = stream.as_raw_fd();
        let buf_sz: libc::c_int = 4 * 1024 * 1024;
        unsafe {
            libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_SNDBUF,
                (&buf_sz as *const libc::c_int).cast(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
            libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_RCVBUF,
                (&buf_sz as *const libc::c_int).cast(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
        }
    }
}

fn rx_worker(
    mut stream: TcpStream,
    mrs: Arc<RwLock<Vec<Option<MrEntry>>>>,
    closed: Arc<AtomicBool>,
) {
    configure_tcp_stream(&stream);
    let mut hdr = [0u8; 8];
    let mut op_hdr = [0u8; 16];
    let mut scratch = Vec::<u8>::new();

    while !closed.load(Ordering::Relaxed) {
        if stream.read_exact(&mut hdr).is_err() {
            break;
        }
        let magic = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let n_ops = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        if magic != TCP_FRAME_MAGIC || n_ops == 0 || n_ops > 64 {
            break;
        }
        let mut ok = true;
        for _ in 0..n_ops {
            if stream.read_exact(&mut op_hdr).is_err() {
                ok = false;
                break;
            }
            let remote_addr = u64::from_le_bytes(op_hdr[0..8].try_into().unwrap());
            let rkey = u32::from_le_bytes(op_hdr[8..12].try_into().unwrap());
            let length = u32::from_le_bytes(op_hdr[12..16].try_into().unwrap());
            let len_usize = length as usize;

            let valid = {
                let guard = mrs.read().unwrap_or_else(|e| e.into_inner());
                rkey > 0
                    && guard
                        .get((rkey - 1) as usize)
                        .and_then(|entry| *entry)
                        .is_some_and(|mr| {
                            remote_addr >= mr.addr
                                && remote_addr
                                    .checked_add(u64::from(length))
                                    .is_some_and(|end| end <= mr.addr + mr.len)
                        })
            };

            if !valid {
                if len_usize > 0 {
                    scratch.resize(len_usize.min(65536), 0);
                    let mut rem = len_usize;
                    while rem > 0 {
                        let chunk = rem.min(scratch.len());
                        if stream.read_exact(&mut scratch[..chunk]).is_err() {
                            break;
                        }
                        rem -= chunk;
                    }
                }
                ok = false;
                break;
            }

            if length == 8 && (remote_addr & 7) == 0 {
                let mut buf = [0u8; 8];
                if stream.read_exact(&mut buf).is_err() {
                    ok = false;
                    break;
                }
                let val = u64::from_ne_bytes(buf);
                std::sync::atomic::fence(Ordering::Release);
                // SAFETY: `remote_addr..remote_addr+8` was validated inside a registered MR and is 8-byte aligned.
                unsafe {
                    (*(remote_addr as *const AtomicU64)).store(val, Ordering::Release);
                }
            } else if length == 4 && (remote_addr & 3) == 0 {
                let mut buf = [0u8; 4];
                if stream.read_exact(&mut buf).is_err() {
                    ok = false;
                    break;
                }
                let val = u32::from_ne_bytes(buf);
                std::sync::atomic::fence(Ordering::Release);
                // SAFETY: `remote_addr..remote_addr+4` was validated inside a registered MR and is 4-byte aligned.
                unsafe {
                    (*(remote_addr as *const AtomicU32)).store(val, Ordering::Release);
                }
            } else if len_usize > 0 {
                // SAFETY: `remote_addr..remote_addr+len_usize` was validated inside a registered MR.
                let dst = unsafe { std::slice::from_raw_parts_mut(remote_addr as *mut u8, len_usize) };
                if stream.read_exact(dst).is_err() {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            break;
        }
    }
}

impl VerbsBackend for TcpVerbs {
    type HcaHandle = usize;
    type MrHandle = (usize, usize);
    type CqHandle = usize;
    type QpHandle = usize;

    fn open_hca(&self, name: &str, _gid_index: u8) -> Result<(Self::HcaHandle, HcaPortInfo), String> {
        let ip = resolve_tcp_ipv4(name)?;
        let listener = TcpListener::bind(SocketAddrV4::new(ip, 0))
            .map_err(|e| format!("TCP transport bind({ip}:0) failed: {e}"))?;
        let local_addr = match listener
            .local_addr()
            .map_err(|e| format!("TCP local_addr failed: {e}"))?
        {
            SocketAddr::V4(v4) => v4,
            SocketAddr::V6(_) => return Err("unexpected IPv6 socket".into()),
        };

        let mrs = Arc::new(RwLock::new(Vec::<Option<MrEntry>>::new()));
        let closed = Arc::new(AtomicBool::new(false));
        let mrs_bg = Arc::clone(&mrs);
        let closed_bg = Arc::clone(&closed);

        let accept_thread = thread::Builder::new()
            .name(format!("flare-tcp-rx-{}", local_addr.port()))
            .spawn(move || {
                while let Ok((stream, _peer)) = listener.accept() {
                    if closed_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    let mrs_conn = Arc::clone(&mrs_bg);
                    let closed_conn = Arc::clone(&closed_bg);
                    let _ = thread::Builder::new()
                        .name("flare-tcp-qp-rx".into())
                        .spawn(move || rx_worker(stream, mrs_conn, closed_conn));
                }
            })
            .map_err(|e| format!("failed to spawn TCP accept thread: {e}"))?;

        let hca = Arc::new(TcpHca {
            local_addr,
            mrs,
            closed,
            accept_thread: Mutex::new(Some(accept_thread)),
        });

        let mut hcas = self.state.hcas.lock().unwrap();
        let idx = hcas.len();
        hcas.push(Some(hca));

        let octets = ip.octets();
        let mut gid = [0u8; 16];
        gid[10] = 0xff;
        gid[11] = 0xff;
        gid[12..16].copy_from_slice(&octets);

        Ok((
            idx,
            HcaPortInfo {
                lid: local_addr.port(),
                mtu: TCP_IBV_MTU_4096,
                gid,
            },
        ))
    }

    fn close_hca(&self, hca: Self::HcaHandle) {
        let entry = {
            let mut hcas = self.state.hcas.lock().unwrap();
            hcas.get_mut(hca).and_then(Option::take)
        };
        if let Some(h) = entry {
            h.closed.store(true, Ordering::Release);
            let _ = TcpStream::connect_timeout(
                &SocketAddr::V4(h.local_addr),
                Duration::from_millis(200),
            );
            if let Some(handle) = h.accept_thread.lock().unwrap().take() {
                let _ = handle.join();
            }
        }
    }

    unsafe fn reg_mr(
        &self,
        hca: Self::HcaHandle,
        addr: *mut u8,
        len: usize,
        _access: std::ffi::c_int,
    ) -> Result<RegisteredMr<Self::MrHandle>, String> {
        let h = {
            let hcas = self.state.hcas.lock().unwrap();
            hcas.get(hca)
                .and_then(|o| o.as_ref())
                .cloned()
                .ok_or_else(|| format!("invalid TCP HCA handle {hca}"))?
        };
        let mut mrs = h.mrs.write().unwrap();
        let mr_idx = mrs.len();
        mrs.push(Some(MrEntry {
            addr: addr as u64,
            len: len as u64,
        }));
        let key = (mr_idx as u32) + 1;
        Ok(RegisteredMr {
            handle: (hca, mr_idx),
            lkey: key,
            rkey: key,
        })
    }

    fn dereg_mr(&self, hca: Self::HcaHandle, mr: Self::MrHandle) {
        let h = {
            let hcas = self.state.hcas.lock().unwrap();
            hcas.get(hca).and_then(|o| o.as_ref()).cloned()
        };
        if let Some(h) = h {
            let mut mrs = h.mrs.write().unwrap();
            if let Some(slot) = mrs.get_mut(mr.1) {
                *slot = None;
            }
        }
    }

    fn create_cq(&self, _hca: Self::HcaHandle, _cqe: i32) -> Result<Self::CqHandle, String> {
        let cq = Arc::new(TcpCq {
            queue: Mutex::new(VecDeque::with_capacity(256)),
        });
        let mut cqs = self.state.cqs.lock().unwrap();
        let idx = cqs.len();
        cqs.push(Some(cq));
        Ok(idx)
    }

    fn destroy_cq(&self, _hca: Self::HcaHandle, cq: Self::CqHandle) {
        let mut cqs = self.state.cqs.lock().unwrap();
        if let Some(slot) = cqs.get_mut(cq) {
            *slot = None;
        }
    }

    fn create_rc_qp_init(
        &self,
        _hca: Self::HcaHandle,
        cq: Self::CqHandle,
        _max_send_wr: u32,
    ) -> Result<CreatedQp<Self::QpHandle>, String> {
        let cq_arc = {
            let cqs = self.state.cqs.lock().unwrap();
            cqs.get(cq)
                .and_then(|o| o.as_ref())
                .cloned()
                .ok_or_else(|| format!("invalid TCP CQ handle {cq}"))?
        };
        let qp = Arc::new(TcpQp {
            cq: cq_arc,
            stream: Mutex::new(None),
            tx_buf: Mutex::new(Vec::with_capacity(65536)),
        });
        let mut qps = self.state.qps.lock().unwrap();
        let idx = qps.len();
        qps.push(Some(qp));
        Ok(CreatedQp {
            handle: idx,
            qp_num: (idx as u32) + 1,
            max_inline: TCP_MAX_INLINE,
        })
    }

    fn connect_rc_qp(&self, qp: Self::QpHandle, params: &QpConnectParams) -> Result<(), String> {
        let qp_arc = {
            let qps = self.state.qps.lock().unwrap();
            qps.get(qp)
                .and_then(|o| o.as_ref())
                .cloned()
                .ok_or_else(|| format!("invalid TCP QP handle {qp}"))?
        };
        let ip = Ipv4Addr::new(
            params.dgid[12],
            params.dgid[13],
            params.dgid[14],
            params.dgid[15],
        );
        let port = params.dlid;
        if port == 0 {
            return Err(format!("invalid remote TCP port 0 for {ip}"));
        }
        let target = SocketAddr::V4(SocketAddrV4::new(ip, port));
        let deadline = Instant::now() + Duration::from_secs(10);
        let stream = loop {
            match TcpStream::connect_timeout(&target, Duration::from_secs(2)) {
                Ok(s) => break s,
                Err(_) if Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(25));
                }
                Err(e) => return Err(format!("TCP connect({target}) failed: {e}")),
            }
        };
        configure_tcp_stream(&stream);
        *qp_arc.stream.lock().unwrap() = Some(stream);
        Ok(())
    }

    fn destroy_qp(&self, qp: Self::QpHandle) {
        let mut qps = self.state.qps.lock().unwrap();
        if let Some(slot) = qps.get_mut(qp) {
            *slot = None;
        }
    }

    fn post_rdma_write_chain(&self, qp: Self::QpHandle, ops: &[RdmaWriteOp]) -> Result<(), i32> {
        if ops.is_empty() {
            return Ok(());
        }
        let qp_arc = {
            let qps = self.state.qps.lock().unwrap();
            match qps.get(qp).and_then(|o| o.as_ref()) {
                Some(q) => Arc::clone(q),
                None => return Err(libc::EINVAL),
            }
        };
        let mut tx_buf = qp_arc.tx_buf.lock().unwrap();
        tx_buf.clear();
        let total_payload: usize = ops.iter().map(|o| o.length as usize).sum();
        tx_buf.reserve(8 + ops.len() * 16 + total_payload);
        tx_buf.extend_from_slice(&TCP_FRAME_MAGIC.to_le_bytes());
        tx_buf.extend_from_slice(&(ops.len() as u32).to_le_bytes());
        for op in ops {
            tx_buf.extend_from_slice(&op.remote_addr.to_le_bytes());
            tx_buf.extend_from_slice(&op.rkey.to_le_bytes());
            tx_buf.extend_from_slice(&op.length.to_le_bytes());
            if op.length > 0 {
                // SAFETY: caller (`RoceProxy`) guarantees `local_addr..local_addr+length` is valid.
                let src = unsafe {
                    std::slice::from_raw_parts(op.local_addr as *const u8, op.length as usize)
                };
                tx_buf.extend_from_slice(src);
            }
        }
        let mut stream_guard = qp_arc.stream.lock().unwrap();
        let Some(stream) = stream_guard.as_mut() else {
            return Err(libc::ENOTCONN);
        };
        if let Err(e) = stream.write_all(&tx_buf) {
            return Err(e.raw_os_error().unwrap_or(libc::EIO));
        }
        drop(stream_guard);
        drop(tx_buf);

        let mut cq_q = qp_arc.cq.queue.lock().unwrap();
        for op in ops {
            if op.signaled {
                cq_q.push_back(WorkCompletion {
                    wr_id: op.wr_id,
                    status: IBV_WC_SUCCESS,
                    vendor_err: 0,
                });
            }
        }
        Ok(())
    }

    fn poll_cq(&self, cq: Self::CqHandle, out: &mut [WorkCompletion]) -> Result<usize, i32> {
        let cq_arc = {
            let cqs = self.state.cqs.lock().unwrap();
            match cqs.get(cq).and_then(|o| o.as_ref()) {
                Some(c) => Arc::clone(c),
                None => return Err(libc::EINVAL),
            }
        };
        let mut q = cq_arc.queue.lock().unwrap();
        let mut count = 0;
        while count < out.len() {
            if let Some(wc) = q.pop_front() {
                out[count] = wc;
                count += 1;
            } else {
                break;
            }
        }
        Ok(count)
    }

    fn wc_status_str(&self, status: u32) -> String {
        if status == IBV_WC_SUCCESS {
            "TCP_WC_SUCCESS".into()
        } else {
            format!("TCP_WC_ERROR({status})")
        }
    }
}

/// Dispatch backend supporting either native RDMA (`LiveVerbs`) or TCP sockets (`TcpVerbs`).
#[derive(Clone)]
pub enum TransportVerbs {
    Live(LiveVerbs),
    Tcp(TcpVerbs),
}

impl Default for TransportVerbs {
    fn default() -> Self {
        Self::Live(LiveVerbs)
    }
}

impl TransportVerbs {
    pub fn for_devices(hca_names: &[&str]) -> Self {
        if !hca_names.is_empty() && hca_names.iter().all(|n| is_tcp_device_name(n)) {
            Self::Tcp(TcpVerbs::new())
        } else {
            Self::Live(LiveVerbs)
        }
    }
}

#[derive(Clone, Copy)]
pub enum TransportHca {
    Live(LiveHca),
    Tcp(usize),
}

#[derive(Clone, Copy)]
pub enum TransportMr {
    Live(LiveMr),
    Tcp((usize, usize)),
}

#[derive(Clone, Copy)]
pub enum TransportCq {
    Live(LiveCq),
    Tcp(usize),
}

#[derive(Clone, Copy)]
pub enum TransportQp {
    Live(LiveQp),
    Tcp(usize),
}

impl VerbsBackend for TransportVerbs {
    type HcaHandle = TransportHca;
    type MrHandle = TransportMr;
    type CqHandle = TransportCq;
    type QpHandle = TransportQp;

    fn open_hca(&self, name: &str, gid_index: u8) -> Result<(Self::HcaHandle, HcaPortInfo), String> {
        match self {
            Self::Live(v) => v.open_hca(name, gid_index).map(|(h, i)| (TransportHca::Live(h), i)),
            Self::Tcp(v) => v.open_hca(name, gid_index).map(|(h, i)| (TransportHca::Tcp(h), i)),
        }
    }

    fn close_hca(&self, hca: Self::HcaHandle) {
        match (self, hca) {
            (Self::Live(v), TransportHca::Live(h)) => v.close_hca(h),
            (Self::Tcp(v), TransportHca::Tcp(h)) => v.close_hca(h),
            _ => {}
        }
    }

    unsafe fn reg_mr(
        &self,
        hca: Self::HcaHandle,
        addr: *mut u8,
        len: usize,
        access: std::ffi::c_int,
    ) -> Result<RegisteredMr<Self::MrHandle>, String> {
        match (self, hca) {
            (Self::Live(v), TransportHca::Live(h)) => unsafe { v.reg_mr(h, addr, len, access) }.map(|r| {
                RegisteredMr {
                    handle: TransportMr::Live(r.handle),
                    lkey: r.lkey,
                    rkey: r.rkey,
                }
            }),
            (Self::Tcp(v), TransportHca::Tcp(h)) => unsafe { v.reg_mr(h, addr, len, access) }.map(|r| {
                RegisteredMr {
                    handle: TransportMr::Tcp(r.handle),
                    lkey: r.lkey,
                    rkey: r.rkey,
                }
            }),
            _ => Err("mismatched transport backend and HCA handle".into()),
        }
    }

    fn dereg_mr(&self, hca: Self::HcaHandle, mr: Self::MrHandle) {
        match (self, hca, mr) {
            (Self::Live(v), TransportHca::Live(h), TransportMr::Live(m)) => v.dereg_mr(h, m),
            (Self::Tcp(v), TransportHca::Tcp(h), TransportMr::Tcp(m)) => v.dereg_mr(h, m),
            _ => {}
        }
    }

    fn create_cq(&self, hca: Self::HcaHandle, cqe: i32) -> Result<Self::CqHandle, String> {
        match (self, hca) {
            (Self::Live(v), TransportHca::Live(h)) => v.create_cq(h, cqe).map(TransportCq::Live),
            (Self::Tcp(v), TransportHca::Tcp(h)) => v.create_cq(h, cqe).map(TransportCq::Tcp),
            _ => Err("mismatched transport backend and HCA handle".into()),
        }
    }

    fn destroy_cq(&self, hca: Self::HcaHandle, cq: Self::CqHandle) {
        match (self, hca, cq) {
            (Self::Live(v), TransportHca::Live(h), TransportCq::Live(c)) => v.destroy_cq(h, c),
            (Self::Tcp(v), TransportHca::Tcp(h), TransportCq::Tcp(c)) => v.destroy_cq(h, c),
            _ => {}
        }
    }

    fn create_rc_qp_init(
        &self,
        hca: Self::HcaHandle,
        cq: Self::CqHandle,
        max_send_wr: u32,
    ) -> Result<CreatedQp<Self::QpHandle>, String> {
        match (self, hca, cq) {
            (Self::Live(v), TransportHca::Live(h), TransportCq::Live(c)) => {
                v.create_rc_qp_init(h, c, max_send_wr).map(|q| CreatedQp {
                    handle: TransportQp::Live(q.handle),
                    qp_num: q.qp_num,
                    max_inline: q.max_inline,
                })
            }
            (Self::Tcp(v), TransportHca::Tcp(h), TransportCq::Tcp(c)) => {
                v.create_rc_qp_init(h, c, max_send_wr).map(|q| CreatedQp {
                    handle: TransportQp::Tcp(q.handle),
                    qp_num: q.qp_num,
                    max_inline: q.max_inline,
                })
            }
            _ => Err("mismatched transport backend and HCA/CQ handle".into()),
        }
    }

    fn connect_rc_qp(&self, qp: Self::QpHandle, params: &QpConnectParams) -> Result<(), String> {
        match (self, qp) {
            (Self::Live(v), TransportQp::Live(q)) => v.connect_rc_qp(q, params),
            (Self::Tcp(v), TransportQp::Tcp(q)) => v.connect_rc_qp(q, params),
            _ => Err("mismatched transport backend and QP handle".into()),
        }
    }

    fn destroy_qp(&self, qp: Self::QpHandle) {
        match (self, qp) {
            (Self::Live(v), TransportQp::Live(q)) => v.destroy_qp(q),
            (Self::Tcp(v), TransportQp::Tcp(q)) => v.destroy_qp(q),
            _ => {}
        }
    }

    fn post_rdma_write_chain(&self, qp: Self::QpHandle, ops: &[RdmaWriteOp]) -> Result<(), i32> {
        match (self, qp) {
            (Self::Live(v), TransportQp::Live(q)) => v.post_rdma_write_chain(q, ops),
            (Self::Tcp(v), TransportQp::Tcp(q)) => v.post_rdma_write_chain(q, ops),
            _ => Err(libc::EINVAL),
        }
    }

    fn poll_cq(&self, cq: Self::CqHandle, out: &mut [WorkCompletion]) -> Result<usize, i32> {
        match (self, cq) {
            (Self::Live(v), TransportCq::Live(c)) => v.poll_cq(c, out),
            (Self::Tcp(v), TransportCq::Tcp(c)) => v.poll_cq(c, out),
            _ => Err(libc::EINVAL),
        }
    }

    fn wc_status_str(&self, status: u32) -> String {
        match self {
            Self::Live(v) => v.wc_status_str(status),
            Self::Tcp(v) => v.wc_status_str(status),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::roce_proxy::abi::{
        CTRL15_SLOT_KIND, CTRL15_SLOT_NBYTES, CTRL15_SEQ, KIND_ONESHOT, ROCE_FLAG_STRIDE,
        ROCE_SLOTS, RoceSeqAbi, roce_layout_for_abi,
    };
    use crate::execution::roce_proxy::RoceProxy;

    #[test]
    fn tcp_verbs_two_rank_oneshot_roundtrip() {
        let world = 2usize;
        let slot_bytes = 4096u64;
        let layout = roce_layout_for_abi(RoceSeqAbi::V15U64, world, slot_bytes, 0, 0).unwrap();
        let total = layout.total_bytes as usize;
        // Allocate 64-byte aligned regions via Vec<u64>.
        let mut buf0 = vec![0u64; total / 8];
        let mut buf1 = vec![0u64; total / 8];
        let ptr0 = buf0.as_mut_ptr() as *mut u8;
        let ptr1 = buf1.as_mut_ptr() as *mut u8;

        let p0 = unsafe {
            RoceProxy::create_with_backend_and_abi(
                TransportVerbs::Tcp(TcpVerbs::new()),
                RoceSeqAbi::V15U64,
                world,
                0,
                &["tcp:127.0.0.1"],
                &[0],
                0,
                2,
                ptr0,
                layout.total_bytes,
                slot_bytes,
                0,
                0,
            )
            .expect("create p0")
        };
        let p1 = unsafe {
            RoceProxy::create_with_backend_and_abi(
                TransportVerbs::Tcp(TcpVerbs::new()),
                RoceSeqAbi::V15U64,
                world,
                1,
                &["tcp:127.0.0.1"],
                &[0],
                0,
                2,
                ptr1,
                layout.total_bytes,
                slot_bytes,
                0,
                0,
            )
            .expect("create p1")
        };

        let b0 = p0.local_blob().unwrap();
        let b1 = p1.local_blob().unwrap();
        let mut all = Vec::with_capacity(b0.len() + b1.len());
        all.extend_from_slice(&b0);
        all.extend_from_slice(&b1);

        // Routes: 1 rail per peer, (local_hca=0, remote_hca=0)
        let routes = [0i32, 0, 0, 0];
        p0.connect(&all, &routes, 1).expect("connect p0");
        p1.connect(&all, &routes, 1).expect("connect p1");
        p0.start().expect("start p0");
        p1.start().expect("start p1");

        // Rank 0 sends 1024 bytes of 0xAB, Rank 1 sends 16 bytes of 0xCD (PP-style asymmetric!).
        let seq = 1u64;
        let slot = (seq & 1) as usize;
        unsafe {
            let s0 = ptr0.add((layout.send_off + (slot as u64) * slot_bytes) as usize);
            std::ptr::write_bytes(s0, 0xAB, 1024);
            let ctrl0 = ptr0.add(layout.ctrl_off as usize);
            (*(ctrl0.add(CTRL15_SLOT_NBYTES + slot * 4) as *const AtomicU32))
                .store(1024, Ordering::Relaxed);
            (*(ctrl0.add(CTRL15_SLOT_KIND + slot * 4) as *const AtomicU32))
                .store(KIND_ONESHOT, Ordering::Relaxed);
            (*(ctrl0.add(CTRL15_SEQ) as *const AtomicU64)).store(seq, Ordering::Release);

            let s1 = ptr1.add((layout.send_off + (slot as u64) * slot_bytes) as usize);
            std::ptr::write_bytes(s1, 0xCD, 16);
            let ctrl1 = ptr1.add(layout.ctrl_off as usize);
            (*(ctrl1.add(CTRL15_SLOT_NBYTES + slot * 4) as *const AtomicU32))
                .store(16, Ordering::Relaxed);
            (*(ctrl1.add(CTRL15_SLOT_KIND + slot * 4) as *const AtomicU32))
                .store(KIND_ONESHOT, Ordering::Relaxed);
            (*(ctrl1.add(CTRL15_SEQ) as *const AtomicU64)).store(seq, Ordering::Release);
        }

        // Wait for Rank 1 to receive Rank 0's readiness flag and verify all 1024 bytes.
        let flag1_from0 = unsafe {
            &*(ptr1.add(
                (layout.flag_off + ((0 * ROCE_SLOTS + slot) as u64) * ROCE_FLAG_STRIDE) as usize,
            ) as *const AtomicU64)
        };
        let deadline = Instant::now() + Duration::from_secs(5);
        while flag1_from0.load(Ordering::Acquire) < seq {
            assert!(Instant::now() < deadline, "timed out waiting for TCP flag on rank 1");
            thread::sleep(Duration::from_millis(1));
        }
        let recv1 = unsafe {
            std::slice::from_raw_parts(
                ptr1.add((layout.recv_off + ((0 * ROCE_SLOTS + slot) as u64) * slot_bytes) as usize),
                1024,
            )
        };
        assert!(recv1.iter().all(|&b| b == 0xAB), "rank 1 payload mismatch");

        let flag0_from1 = unsafe {
            &*(ptr0.add(
                (layout.flag_off + ((1 * ROCE_SLOTS + slot) as u64) * ROCE_FLAG_STRIDE) as usize,
            ) as *const AtomicU64)
        };
        while flag0_from1.load(Ordering::Acquire) < seq {
            assert!(Instant::now() < deadline, "timed out waiting for TCP flag on rank 0");
            thread::sleep(Duration::from_millis(1));
        }
        let recv0 = unsafe {
            std::slice::from_raw_parts(
                ptr0.add((layout.recv_off + ((1 * ROCE_SLOTS + slot) as u64) * slot_bytes) as usize),
                16,
            )
        };
        assert!(recv0.iter().all(|&b| b == 0xCD), "rank 0 payload mismatch");

        p0.stop();
        p1.stop();
    }
}
