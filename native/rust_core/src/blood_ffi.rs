// SPDX-License-Identifier: Apache-2.0
// Rust FFI bindings to Blood 0.0.29 staticlib (libforkmind_blood.a)

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendResult {
    pub accepted: i32,
    pub bonus_token: i32,
    pub rescued: i32,
    pub concurrent_spans: i32,
    pub early_rejects: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhotonPlan {
    pub l0_hot_tokens: u32,
    pub l1_mid_chunks: u32,
    pub l2_coarse_chunks: u32,
    pub l3_archive_chunks: u32,
    pub compressed_kv_tokens: u32,
    pub max_concurrent_agents: u32,
}

unsafe extern "C" {
    pub fn blood_thread_enter() -> i32;
    pub fn blood_thread_leave();
    #[allow(dead_code)]
    pub fn blood_last_trap_code() -> i32;

    pub fn forkmind_pend_verify(
        draft_ids_ptr: *const i32,
        draft_ids_len: usize,
        top1_ids_ptr: *const i32,
        top1_ids_len: usize,
        r_vals_ptr: *const f32,
        r_vals_len: usize,
        c_vals_ptr: *const f32,
        c_vals_len: usize,
        tau_r: f32,
        z0: f32,
        lambda_z: f32,
        tau_d: f32,
        w_max: i32,
    ) -> PendResult;

    pub fn forkmind_photon_plan(
        total_tokens: u32,
        hot_window: u32,
        available_kv_mb: u32,
        kv_bytes_per_token: u32,
    ) -> PhotonPlan;

    pub fn forkmind_sleep_step(
        state: u32,
        idle_secs: u32,
        user_active: u32,
        pending_episodes: u32,
    ) -> u32;

    pub fn forkmind_truth_guard(
        current_state: u32,
        requested_state: u32,
        origin_is_bg: u32,
        has_evidence: u32,
    ) -> u32;
}

pub fn pend_verify(
    draft_ids: &[i32],
    top1_ids: &[i32],
    r_vals: &[f32],
    c_vals: &[f32],
    tau_r: f32,
    z0: f32,
    lambda_z: f32,
    tau_d: f32,
    w_max: i32,
) -> PendResult {
    unsafe {
        forkmind_pend_verify(
            draft_ids.as_ptr(),
            draft_ids.len(),
            top1_ids.as_ptr(),
            top1_ids.len(),
            r_vals.as_ptr(),
            r_vals.len(),
            c_vals.as_ptr(),
            c_vals.len(),
            tau_r,
            z0,
            lambda_z,
            tau_d,
            w_max,
        )
    }
}

pub fn photon_plan(
    total_tokens: u32,
    hot_window: u32,
    available_kv_mb: u32,
    kv_bytes_per_token: u32,
) -> PhotonPlan {
    unsafe { forkmind_photon_plan(total_tokens, hot_window, available_kv_mb, kv_bytes_per_token) }
}

pub fn sleep_step(state: u32, idle_secs: u32, user_active: u32, pending_episodes: u32) -> u32 {
    unsafe { forkmind_sleep_step(state, idle_secs, user_active, pending_episodes) }
}

pub fn truth_guard(
    current_state: u32,
    requested_state: u32,
    origin_is_bg: u32,
    has_evidence: u32,
) -> u32 {
    unsafe { forkmind_truth_guard(current_state, requested_state, origin_is_bg, has_evidence) }
}

/// Registers the current thread with the Blood runtime for as long as the guard lives.
pub struct ThreadGuard;

impl ThreadGuard {
    pub fn enter() -> Self {
        unsafe { blood_thread_enter() };
        Self
    }
}

impl Drop for ThreadGuard {
    fn drop(&mut self) {
        unsafe { blood_thread_leave() };
    }
}
