use alloc::{boxed::Box, vec::Vec};

use crate::lock::{rank, Mutex};

/// A pool of free [`wgpu_hal::CommandEncoder`]s, owned by a `Device`.
///
/// Each encoder in this list is in the "closed" state.
///
/// Since a raw [`CommandEncoder`][ce] is itself a pool for allocating
/// raw [`CommandBuffer`][cb]s, this is a pool of pools.
///
/// [`wgpu_hal::CommandEncoder`]: hal::CommandEncoder
/// [ce]: hal::CommandEncoder
/// [cb]: hal::Api::CommandBuffer
///
/// HELIO PATCH: the pool gives back what a burst left in it. An encoder keeps
/// the memory of the largest thing ever recorded into it (on DX12 an
/// `ID3D12CommandAllocator`, tens of MiB with the driver's own state), and
/// upstream never drops a free one, so a device keeps the memory of the most
/// encoders that were ever in flight at once. See [`FreePool`].
pub(crate) struct CommandAllocator {
    free_encoders: Mutex<FreePool<Box<dyn hal::DynCommandEncoder>>>,
}

/// How many acquisitions make one window of [`FreePool`]: a few seconds of
/// frames, so a pause between two busy frames never costs an encoder.
const TRIM_WINDOW: u32 = 2048;

/// Free items, trimmed by their low-water mark.
///
/// The fewest items that were free at any moment of a window is how many the
/// window never needed. Those are dropped when the window ends, the longest
/// unused first. A steady load takes the pool to its low-water mark every
/// frame, so it keeps everything it uses and creates nothing again.
struct FreePool<T> {
    /// A stack: the last one released is the next one taken, so the items
    /// nobody needs collect at the front.
    free: Vec<T>,
    /// Acquisitions left in this window.
    window_left: u32,
    /// The fewest free items seen in this window.
    low_water: usize,
}

impl<T> FreePool<T> {
    const fn new() -> Self {
        Self {
            free: Vec::new(),
            window_left: TRIM_WINDOW,
            // The first window starts with an empty pool.
            low_water: 0,
        }
    }

    /// Take the most recently released item, if one is free, and the items to
    /// drop when this acquisition ends a window.
    fn take(&mut self) -> (Option<T>, Vec<T>) {
        let item = self.free.pop();
        self.low_water = self.low_water.min(self.free.len());
        self.window_left -= 1;
        if self.window_left > 0 {
            return (item, Vec::new());
        }
        let unused = self.free.drain(..self.low_water).collect();
        self.window_left = TRIM_WINDOW;
        self.low_water = self.free.len();
        (item, unused)
    }

    fn put(&mut self, item: T) {
        self.free.push(item);
    }
}

impl CommandAllocator {
    pub(crate) fn new() -> Self {
        Self {
            free_encoders: Mutex::new(rank::COMMAND_ALLOCATOR_FREE_ENCODERS, FreePool::new()),
        }
    }

    /// Return a fresh [`wgpu_hal::CommandEncoder`] in the "closed" state.
    ///
    /// If we have free encoders in the pool, take one of those. Otherwise,
    /// create a new one on `device`.
    ///
    /// [`wgpu_hal::CommandEncoder`]: hal::CommandEncoder
    pub(crate) fn acquire_encoder(
        &self,
        device: &dyn hal::DynDevice,
        queue: &dyn hal::DynQueue,
    ) -> Result<Box<dyn hal::DynCommandEncoder>, hal::DeviceError> {
        let (encoder, unused) = self.free_encoders.lock().take();
        // Destroyed outside the lock: other threads record meanwhile.
        drop(unused);
        match encoder {
            Some(encoder) => Ok(encoder),
            None => unsafe {
                let hal_desc = hal::CommandEncoderDescriptor { label: None, queue };
                device.create_command_encoder(&hal_desc)
            },
        }
    }

    /// Add `encoder` back to the free pool.
    pub(crate) fn release_encoder(&self, encoder: Box<dyn hal::DynCommandEncoder>) {
        self.free_encoders.lock().put(encoder);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs `frames` frames that each hold `in_flight` items at once, and
    /// returns how many items had to be created.
    fn run(pool: &mut FreePool<u32>, frames: u32, in_flight: usize) -> usize {
        let mut created = 0;
        for _ in 0..frames {
            let held: Vec<u32> = (0..in_flight)
                .map(|_| {
                    pool.take().0.unwrap_or_else(|| {
                        created += 1;
                        0
                    })
                })
                .collect();
            for item in held {
                pool.put(item);
            }
        }
        created
    }

    #[test]
    fn a_steady_load_keeps_its_items() {
        let mut pool = FreePool::new();
        assert_eq!(run(&mut pool, 1, 20), 20);
        // Many windows later nothing was dropped, so nothing is made again.
        assert_eq!(run(&mut pool, 10 * TRIM_WINDOW / 20, 20), 0);
        assert_eq!(pool.free.len(), 20);
    }

    #[test]
    fn a_burst_is_given_back() {
        let mut pool = FreePool::new();
        run(&mut pool, 10, 20);
        run(&mut pool, 1, 1000);
        assert_eq!(pool.free.len(), 1000);
        // The window the burst fell in, then one whole window without it.
        assert_eq!(run(&mut pool, 2 * TRIM_WINDOW / 20 + 1, 20), 0);
        assert_eq!(pool.free.len(), 20);
    }

    #[test]
    fn the_longest_unused_go_first() {
        let mut pool = FreePool::new();
        for item in 0..4 {
            pool.put(item);
        }
        pool.low_water = pool.free.len();
        for _ in 0..TRIM_WINDOW {
            let item = pool.take().0.unwrap();
            pool.put(item);
        }
        assert_eq!(pool.free, [3]);
    }
}
