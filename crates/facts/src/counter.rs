// SPDX-License-Identifier: Apache-2.0
//! THE GRID COUNTER'S WRAP LAW (#66, #62 §5 property 5), ONE PLACE FOR THE HOST AND THE DEVICE.
//!
//! A grid counter (`tiles::grid_sync::GridCounter`) is a `u32` that is never reset: every forward
//! adds its arrivals on top of the last's, so it wraps past `u32::MAX` after enough forwards (a
//! counter of 132 arrivals a forward wraps after ~32.5M forwards, ~9 h at 1 ms). A target is
//! therefore a position on the `u32` circle, and [`Target::reached`] compares modulo 2^32. The
//! device's wait and the deadlock check's bound both read this type; neither restates it.

/// A count a grid counter waits for: a position on the `u32` circle.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Target(pub u32);

impl Target {
    /// The furthest a counter may run from a target still waited on, either way, for
    /// [`Self::reached`] to compare right: one less than half the circle. The deadlock check
    /// holds every counter's arrivals in one launch to it, so no waiter is ever further behind.
    pub const MAX_LEAD: u32 = i32::MAX as u32;

    /// Whether a counter reading `current` has reached this target: the modular compare, so a
    /// counter that wrapped past `u32::MAX` still compares right. Sound while the counter is no
    /// more than [`Self::MAX_LEAD`] from the target.
    #[inline(always)]
    pub const fn reached(self, current: u32) -> bool {
        current.wrapping_sub(self.0) as i32 >= 0
    }

    /// The target `n` arrivals past this one.
    #[inline(always)]
    pub const fn after(self, n: u32) -> Self {
        Target(self.0.wrapping_add(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_target_is_reached_across_the_wrap_and_within_the_lead() {
        let t = Target(u32::MAX - 1).after(3);
        assert_eq!(t, Target(1));
        assert!(!Target(1).reached(u32::MAX));
        assert!(Target(1).reached(1));
        assert!(Target(1).reached(2));
        // At the lead, still right; one past it, the compare reads the counter as behind.
        assert!(Target(0).reached(Target::MAX_LEAD));
        assert!(!Target(0).reached(Target::MAX_LEAD + 1));
    }
}
