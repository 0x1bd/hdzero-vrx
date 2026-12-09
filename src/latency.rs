use std::collections::VecDeque;
use std::time::{Duration, Instant};

pub struct IngressClock {
    arrivals: VecDeque<(u64, Instant)>,
    input_msps: u64,
    ofdm_msps: u64,
}

impl IngressClock {
    pub fn new(input_msps: u32, ofdm_msps: u32) -> Self {
        Self {
            arrivals: VecDeque::with_capacity(640),
            input_msps: input_msps.into(),
            ofdm_msps: ofdm_msps.into(),
        }
    }

    pub fn record(&mut self, input_end: u64, arrived: Instant) {
        self.arrivals.push_back((input_end, arrived));
        while self
            .arrivals
            .front()
            .is_some_and(|(sample, _)| input_end - sample > self.input_msps * 100_000)
        {
            self.arrivals.pop_front();
        }
    }

    pub fn arrival(&self, sample: u64) -> Instant {
        let input_sample = (sample * self.input_msps).div_ceil(self.ofdm_msps);
        let index = self
            .arrivals
            .partition_point(|(end, _)| *end < input_sample);
        self.arrivals[index.min(self.arrivals.len() - 1)].1
    }
}

pub struct Latencies {
    samples: Vec<[Duration; 5]>,
    pub frames: u64,
}

impl Latencies {
    pub fn new() -> Self {
        Self {
            samples: Vec::with_capacity(120),
            frames: 0,
        }
    }

    pub fn record(&mut self, sample: [Duration; 5]) {
        self.samples.push(sample);
        self.frames += 1;
    }

    pub fn report(&mut self, locked: bool, evm: f32, drops: u64) {
        eprintln!(
            "frames={} locked={} evm_db={:.1} dropped={}",
            self.frames, locked, evm, drops
        );
        let count = self.samples.len();
        if count != 0 {
            for (index, label) in [
                "first_iq_to_output",
                "last_iq_to_decoded",
                "image_processing",
                "output_write",
                "last_iq_to_output",
            ]
            .into_iter()
            .enumerate()
            {
                self.samples.sort_unstable_by_key(|sample| sample[index]);
                let p50 = self.samples[(count * 50).div_ceil(100) - 1][index];
                let p95 = self.samples[(count * 95).div_ceil(100) - 1][index];
                eprintln!(
                    "latency_ms {label} p50={:.3} p95={:.3} n={count}",
                    p50.as_secs_f64() * 1e3,
                    p95.as_secs_f64() * 1e3
                );
            }
            self.samples.clear();
        }
    }
}
