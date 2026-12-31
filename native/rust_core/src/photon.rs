// SPDX-License-Identifier: Apache-2.0
// PHOTON Multi-Agent Hierarchical KV Slot Manager (Rust + Blood FFI)
use crate::blood_ffi::{self, PhotonPlan};

#[derive(Debug, Clone)]
pub struct AgentSlot {
    #[allow(dead_code)]
    pub agent_id: u32,
    pub context_tokens: u32,
    pub plan: PhotonPlan,
}

pub struct PhotonScheduler {
    pub available_kv_mb: u32,
    pub kv_bytes_per_token: u32,
    pub hot_window: u32,
    pub slots: Vec<AgentSlot>,
}

impl PhotonScheduler {
    pub fn new(available_kv_mb: u32, kv_bytes_per_token: u32, hot_window: u32) -> Self {
        Self {
            available_kv_mb,
            kv_bytes_per_token,
            hot_window,
            slots: Vec::new(),
        }
    }

    pub fn admit_agent(&mut self, agent_id: u32, context_tokens: u32) -> Option<PhotonPlan> {
        let plan = blood_ffi::photon_plan(
            context_tokens,
            self.hot_window,
            self.available_kv_mb,
            self.kv_bytes_per_token,
        );
        if (self.slots.len() as u32) >= plan.max_concurrent_agents {
            return None;
        }
        self.slots.push(AgentSlot {
            agent_id,
            context_tokens,
            plan,
        });
        Some(plan)
    }

    pub fn total_logical_tokens(&self) -> u64 {
        self.slots.iter().map(|s| s.context_tokens as u64).sum()
    }

    pub fn total_compressed_kv_tokens(&self) -> u64 {
        self.slots
            .iter()
            .map(|s| s.plan.compressed_kv_tokens as u64)
            .sum()
    }
}
