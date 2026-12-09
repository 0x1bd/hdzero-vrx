use std::time::Instant;

use crate::hdzero::Layout;

pub struct Frame<'a> {
    pub pixels: &'a mut [u8],
    pub layout: Layout,
    pub first_input: Instant,
    pub last_input: Instant,
}

pub trait ImageProcessor {
    fn process(&mut self, frame: &mut Frame<'_>);
}

pub struct Passthrough;

impl ImageProcessor for Passthrough {
    fn process(&mut self, _: &mut Frame<'_>) {}
}
